"""Fixed-batch SGLang model runner, without a server or speculation.

For stock, put an unmodified upstream python/ on PYTHONPATH and pass that
directory as --stock-root. For the Furnace fork, omit --stock-root and set
FURNACE_MEGAKERNEL=1. Use SGLANG_USE_AITER=1 and HIP_FORCE_DEV_KERNARG=1 on
ROCm. Run directly, not via torchrun; compare to mimo_decode.py with
--sync-each-step --capacity 4096 --full-prompt on the same GPUs. Warm
generation starts with tokenized input and includes the first sample.
"""

import argparse
import inspect
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from sglang.benchmark import one_batch as bench
from mimo_timing import ReplayTimer, Timings, Trajectories, batch_arguments, prompt_rows


def _verify_origin(root, *objects):
    for obj in objects:
        source = Path(inspect.getfile(obj)).resolve()
        if not source.is_relative_to(root.resolve()):
            raise RuntimeError(f'expected stock SGLang under {root}, imported {source}')


@torch.inference_mode()
def _measure(opts, rank, model, tokenizer, timer, prompts):
    runner = model.torch_runner
    mk = getattr(runner.model, '_megakernel', None)
    if opts.stock_root:
        _verify_origin(opts.stock_root, bench, type(runner), type(runner.model))
        if hasattr(runner.model, '_megakernel'):
            raise RuntimeError('stock model exposes a Furnace megakernel')
    elif mk is None or not mk.uses.get(('mxfp4_moe', 1)) or not mk.uses.get(('full_layer_attn', 1)):
        raise RuntimeError('Furnace did not capture single-row attention and MXFP4 experts')
    size = len(prompts)
    if not rank:
        expert = next((m for m in runner.model.modules() if hasattr(m, 'w13_weight')), None)
        print(json.dumps(dict(backend='stock' if opts.stock_root else 'megakernel', tp=opts.tp,
                              batch_size=size, prompt=prompts[0] if size == 1 else prompts,
                              steps=opts.steps, sync_each_step=True, forward_only=opts.forward_only,
                              model=type(runner.model).__name__, source=inspect.getfile(type(runner.model)),
                              attention=type(runner.attn_backend).__name__,
                              experts=str(expert.w13_weight.dtype) if expert is not None else None)), flush=True)
    timings = Timings(opts.steps, timer, size)
    history = torch.empty((opts.steps + 1, size), device=torch.device('cuda', rank), dtype=torch.long)
    trajectories = Trajectories(opts.record_trials)
    # Delegate the whole step (including sampling metadata) to this version
    # of SGLang. Reject any decode that silently falls back to eager execution.
    forward = runner.forward

    def graph_forward(*args, **kwargs):
        result = forward(*args, **kwargs)
        if not result.can_run_graph:
            raise RuntimeError('reference decode missed graph capture')
        return result

    for trial in range(opts.trials + 1):
        requests = bench.prepare_synthetic_inputs_for_latency_test(size, len(prompts[0]), prompts)
        for request in requests:
            request.sampling_params.max_new_tokens = opts.steps + 1
        dist.barrier(device_ids=[rank])
        model.synchronize()
        timings.begin()
        model.clear()
        token, _, batch = model.extend(requests)
        history[0].copy_(token.view(size))
        model.synchronize()
        runner.forward = graph_forward
        try:
            timings.first_token()
            for i in range(opts.steps):
                token, logits = model.decode(token, batch)
                history[i+1].copy_(token.view(size))
                model.synchronize()
            timings.finish(token.device, trial)
        finally:
            runner.forward = forward
        if mk is not None and mk.check_guard():
            raise RuntimeError('megakernel guard tripped')
        if not torch.isfinite(logits).any(-1).all() or torch.isnan(logits).any():
            raise RuntimeError('invalid reference logits')
        trajectories.collect(history, trial)
    if not rank:
        print(json.dumps(dict(**timings.summary(), **trajectories.result(tokenizer.decode),
                              guard=mk.guard_summary() if mk is not None else None), ensure_ascii=False), flush=True)


def _worker(rank, server, ports, opts):
    ranks = bench.SpawnRanks(world_rank=bench.spawn_world_rank(server, tp_rank=rank, pp_rank=0), gpu_id=rank)
    bench.publish(server, role='scheduler', ranks=ranks)
    bench._init_process_global_configs()
    bench.configure_logger(server, prefix=f' TP{rank}')
    model, tokenizer = bench.load_model(server, ports, rank, rank)
    timer = None
    try:
        if opts.forward_only:
            # runner.forward includes preparation and dispatch. Instrument the
            # actual graph, not host work or sampling on either side of it.
            backend = model.torch_runner.decode_cuda_graph_runner.backend
            timer = ReplayTimer(backend.replay, opts.steps)
            backend.replay = timer
        encoded = [tokenizer.encode(text, add_special_tokens=False) for text in opts.prompt]
        for size in opts.batch_size:
            prompts = prompt_rows(encoded, size, 4096, opts.steps)
            if size > model.max_batch_size(len(prompts[0]), opts.steps + 1):
                raise ValueError('batch exceeds SGLang token pool')
            _measure(opts, rank, model, tokenizer, timer, prompts)
    finally:
        if timer:
            backend.replay = timer.replay
        bench.destroy_model_parallel()
        bench.destroy_distributed_environment()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--tp', type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument('--stock-root', type=Path, help='benchmark stock SGLang from this Python import root')
    parser.add_argument('--attention-backend', default='triton', choices=('auto', 'triton', 'aiter'),
                        help='MiMo has asymmetric QK/V; use auto for standard dense decoders')
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--forward-only', action='store_true', help='time only forward graph replay with GPU events')
    opts = batch_arguments(parser)
    largest = max(opts.batch_size)
    if opts.stock_root:
        if os.environ.get('FURNACE_MEGAKERNEL') not in (None, '0'):
            parser.error('unset FURNACE_MEGAKERNEL for the stock runner')
        _verify_origin(opts.stock_root, bench, bench.ServerArgs)
    elif opts.tp not in (4, 8) or largest != 1:
        parser.error('the single-request Furnace reference requires TP4 or TP8')
    server = bench.ServerArgs(
        model_path=opts.directory, tp_size=opts.tp, trust_remote_code=opts.trust_remote_code,
        dtype='bfloat16', kv_cache_dtype='bfloat16',
        attention_backend=None if opts.attention_backend == 'auto' else opts.attention_backend,
        mem_fraction_static=.93 if opts.tp <= 2 else .56,
        context_length=4096, max_total_tokens=8192, max_running_requests=max(4, largest),
        chunked_prefill_size=2048, max_prefill_tokens=2048,
        cuda_graph_config={'decode': {'backend': 'full', 'bs': sorted(set(opts.batch_size)), 'max_bs': largest},
                           'prefill': {'backend': 'disabled'}},
    )
    server.resolve_once()
    bench._set_envs_and_config(server)
    ports = bench.PortArgs.init_new(server)
    torch.multiprocessing.spawn(_worker, args=(server, ports, opts), nprocs=opts.tp)


if __name__ == '__main__':
    main()
