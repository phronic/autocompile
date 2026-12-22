"""Real-weight fixed-batch decode. Run MiMo directly or with torchrun --nproc-per-node=4.

For a single-device Hugging Face full-attention decoder (e.g. Qwen3), install
Transformers and use --transformers with a local checkpoint and a raw prompt.
Use --full-prompt to compile prefill as a second shape of the same callable.
Warm generation includes prefill and the first sample, not loading or compilation.
Use --batch-size 1 2 4 8 and repeat --prompt for independent equal-length requests.
Throughput is aggregate; ms_per_token is the latency of one batched step.
"""

import argparse
import inspect
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from mimo_timing import ReplayTimer, Timings, Trajectories, batch_arguments, prompt_rows

import autocompile
from autocompile.mimo import load_model


def _report(rank, **fields):
    if rank == 0:
        print(json.dumps(fields, ensure_ascii=False), flush=True)


def _args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--backend', choices=('autocompile', 'inductor', 'eager'), default='autocompile')
    p.add_argument('--layers', type=int, help='only run the first N layers for diagnostics')
    p.add_argument('--transformers', action='store_true', help='use the checkpoint’s AutoModelForCausalLM and StaticCache')
    p.add_argument('--capacity', type=int, default=128)
    p.add_argument('--chat', action='store_true', help='format a single non-thinking user message')
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--check', action='store_true', help='compare final prompt logits with uncaptured eager PyTorch')
    p.add_argument('--full-prompt', action='store_true', help='prefill in one model call instead of replaying one ID at a time')
    p.add_argument('--no-autotune', action='store_true')
    p.add_argument('--local-tp', action='store_true', help='one xGMI node, rank i on device i: fuse short BF16 sums')
    p.add_argument('--sync-each-step', action='store_true', help='also include a host synchronization after every decode')
    p.add_argument('--forward-only', action='store_true', help='time only forward graph replay with GPU events')
    args = batch_arguments(p)
    if args.transformers and (args.layers is not None or args.local_tp or args.chat):
        p.error('--transformers expects a complete single-GPU model and a raw prompt')
    return args


def _transformers(lm, device, capacity, batch):
    from transformers import StaticCache
    cfg = lm.config
    cache = StaticCache(config=cfg, max_cache_len=capacity)
    if any(layer.is_sliding for layer in cache.layers):
        raise ValueError('--transformers requires full attention in every layer')
    head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    cache.early_initialization(batch, cfg.num_key_value_heads, head_dim, lm.dtype, device)
    # Generation only consumes the final prompt row. Avoid a [T, vocab]
    # projection when the model exposes the standard Transformers option.
    options = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(lm.forward).parameters else {}

    def forward(token, position):
        mask = torch.arange(capacity, device=device) <= position[:, None]
        output = lm(input_ids=token, position_ids=position[None], attention_mask=mask[None, None],
                    past_key_values=cache, use_cache=True, **options)
        return output.logits[:, -1]

    return forward, cache


@torch.inference_mode()
def run(args, device, rank, tp):
    tokenizer = Tokenizer.from_file(str(args.directory / 'tokenizer.json'))
    texts = args.prompt
    if args.chat:
        texts = [f'<|im_start|>user\n{text}<|im_end|><|im_start|>assistant\n<think></think>' for text in texts]
    encoded = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    largest = max(args.batch_size)
    prompt_rows(encoded, largest, args.capacity, args.steps)
    start = time.perf_counter()
    if args.transformers:
        if tp != 1:
            raise ValueError('--transformers supports only a single GPU')
        from transformers import AutoModelForCausalLM

        lm = AutoModelForCausalLM.from_pretrained(
            args.directory, dtype=torch.bfloat16, device_map={'': device}, attn_implementation='sdpa',
            local_files_only=True,
        ).eval()
        layers = lm.config.num_hidden_layers
    else:
        lm = load_model(args.directory, device, args.capacity, rank=rank, tp=tp, layers=args.layers, batch_size=largest)
        layers = len(lm.layers)
    torch.cuda.synchronize()
    _report(rank, layers=layers, load_s=time.perf_counter() - start,
            allocated_gib=torch.cuda.memory_allocated() / (1 << 30))
    for batch in args.batch_size:
        prompts = prompt_rows(encoded, batch, args.capacity, args.steps)
        graph = torch.cuda.CUDAGraph()
        try:
            _measure(args, device, rank, tp, graph, lm, tokenizer, prompts)
        finally:
            # Captured RCCL nodes retain the communicator even on exceptions.
            graph.reset()


def _measure(args, device, rank, tp, graph, lm, tokenizer, prompts):
    batch, length = len(prompts), len(prompts[0])
    _report(rank, device=torch.cuda.get_device_name(device), backend=args.backend, tp=tp, batch_size=batch,
            prompt=prompts[0] if batch == 1 else prompts, capacity=args.capacity, steps=args.steps,
            sync_each_step=args.sync_each_step or args.forward_only, forward_only=args.forward_only,
            full_prompt=args.full_prompt)
    if args.transformers:
        model, cache = _transformers(lm, device, args.capacity, batch)
    else:
        cache = None

        def model(ids, positions):
            return lm(ids, positions, logits_to_keep=1)[:, -1]

    ids = torch.tensor(prompts, device=device, dtype=torch.int64)
    token = ids[:, :1].clone(memory_format=torch.contiguous_format)
    position = torch.zeros(1, device=device, dtype=torch.long)
    history = torch.empty((args.capacity, batch), dtype=torch.long, device=device)
    prompt_positions = torch.arange(length, device=device) if args.full_prompt else None

    def advance(logits, token, position, history):
        next_id = logits.argmax(dim=-1)
        history.index_copy_(0, position, next_id[None])
        token.copy_(next_id[:, None])
        position.add_(1)

    def decode(token, position, history, prompt_ids=None, positions=None):
        if prompt_ids is not None:
            logits = model(prompt_ids, positions)
            position.copy_(positions[-1:])
        else:
            logits = model(token, position)
        if prompt_ids is not None or not args.forward_only:
            advance(logits, token, position, history)
        return logits

    plans = []
    if args.backend == 'autocompile':
        step = autocompile.compile(decode, strict=True, dynamic=False, report=plans.append,
                               autotune=not args.no_autotune, local_tp=args.local_tp)
    elif args.backend == 'inductor':
        step = torch.compile(decode, fullgraph=True, dynamic=False)
    else:
        step = decode

    start = time.perf_counter()
    direct = step(token, position, history)
    if args.forward_only:
        advance(direct, token, position, history)
    torch.cuda.synchronize()
    _report(rank, first_s=time.perf_counter() - start, first_id=token.item() if batch == 1 else token[:, 0].tolist(),
            source=str(plans[0].source) if plans else None, plan=dict(Counter(plans[0].kernels)) if plans else {},
            schedules=plans[0].schedules if plans else {}, workspace=plans[0].workspace_bytes if plans else None)
    if not torch.isfinite(direct).all():
        raise ValueError('nonfinite first-step logits')

    def reset():
        if cache is not None:
            # Every slot in the visible prefix is overwritten before use.
            # Rewind the static cursors, not gigabytes of masked-out KV.
            for layer in cache.layers:
                layer.cumulative_length.zero_()
        position.zero_()
        token.copy_(ids[:, :1])

    for _ in range(2):
        reset()
        step(token, position, history)
    reset()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = step(token, position, history)

    def replay():
        graph.replay()
        if args.forward_only:
            advance(output, token, position, history)

    def prefill():
        reset()
        if args.full_prompt:
            return step(token, position, history, ids, prompt_positions)
        # Teacher-force the prompt through the single-token decode graph.
        for ix in range(length):
            token.copy_(ids[:, ix:ix+1])
            replay()
        return output

    if args.check:
        reset()
        replay()
        torch.testing.assert_close(output, direct, rtol=.02, atol=.02)
        reset()
        if args.full_prompt:
            ref = model(ids, prompt_positions)
        else:
            for ix in range(length):
                ref = model(ids[:, ix:ix+1], torch.full_like(position, ix))
        predicted = prefill()
        cosine = torch.nn.functional.cosine_similarity(predicted.float(), ref.float(), dim=-1)
        eager_ids = ref.argmax(-1)
        _report(rank, eager_id=eager_ids.tolist(), compiled_id=token[:, 0].tolist(), cosine=cosine.tolist(),
                max_abs=(ref.float() - predicted.float()).abs().amax(-1).tolist())
        if not (cosine > .99).all() or not torch.equal(token[:, 0], eager_ids):
            raise ValueError('eager and compiled prompt predictions diverged')

    timer = ReplayTimer(graph.replay, args.steps) if args.forward_only else None
    timings = Timings(args.steps, timer, batch)
    trajectories = Trajectories(args.record_trials)
    for trial in range(args.trials + 1):
        if tp > 1:
            dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize()
        timings.begin()
        prefill()
        torch.cuda.synchronize()
        timings.first_token()
        for _ in range(args.steps):
            if timer:
                timer()
                advance(output, token, position, history)
            else:
                graph.replay()
            if args.sync_each_step or timer:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        timings.finish(device, trial)
        if position.item() != length + args.steps or not torch.isfinite(output).all():
            raise ValueError('decode did not advance or produced nonfinite logits')
        if cache is not None and cache.get_seq_length().item() != position.item():
            raise ValueError('decode and StaticCache positions diverged')
        # The first sample is predicted in prefill, outside the timed loop.
        trajectories.collect(history[length-1:length+args.steps], trial)
    _report(rank, **timings.summary(), **trajectories.result(lambda row: tokenizer.decode(row, skip_special_tokens=False)),
            peak_gib=torch.cuda.max_memory_allocated() / (1 << 30))


def main():
    args = _args()
    rank, tp = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if tp > 1:
        dist.init_process_group('nccl', device_id=device)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            run(args, device, rank, tp)
    finally:
        if tp > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
