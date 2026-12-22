"""Warm offline BF16 Llama 3 comparison on one GPU, targeting vLLM 0.35.0.

Run `python benchmarks/llama3_vllm.py CHECKPOINT OUT BACKEND` separately for
vllm, aiter and autocompile on the same device, then use BACKEND=verify. Run the
worker extension from an importable benchmarks directory. Only token IDs
cross the timed API boundary. No HTTP, tokenization or shared-prefix hits.
"""

import argparse
import json
import os
import statistics
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llama3 import CAPACITY, STEPS, check_cursor, compare, compile_pair, prompt, rewind
from mimo_decode import _transformers


LENGTH = 64
SAMPLES = STEPS + 1


def device_info():
    dev = torch.cuda.get_device_properties(0)
    return dict(device=dev.name, architecture=dev.gcnArchName, uuid=str(dev.uuid),
                torch=str(torch.__version__), hip=torch.version.hip, transformers=version('transformers'))


class WorkerProbe:
    """Worker-side events for the real V1 generation path, not dummy runs."""

    def autocompile_bench_info(self):
        runner, config = self.model_runner, self.vllm_config
        cc = config.compilation_config
        return dict(**device_info(), model=type(runner.get_model()).__name__,
                    attention=sorted({g.backend.get_name() for groups in runner.attn_groups for g in groups}),
                    optimization_level=str(config.optimization_level), compiler=str(cc.mode),
                    graph_mode=str(cc.cudagraph_mode), capture_sizes=list(cc.cudagraph_capture_sizes),
                    async_scheduling=config.scheduler_config.async_scheduling,
                    prefix_cache=config.cache_config.enable_prefix_caching,
                    block_size=config.cache_config.block_size, dtype=str(config.model_config.dtype),
                    kv_dtype=str(config.cache_config.cache_dtype), custom_ops=list(cc.custom_ops))

    def autocompile_bench_begin(self, path):
        # Install only AFTER the uninstrumented wall-clock measurements. In
        # 0.35 record_batch is immediately before the graph/model dispatch;
        # compute_sample_logits ends after the LM head, before sampling.
        runner = self.model_runner
        timer, state = runner.step_timing, runner.model_state
        mark, project = timer.record_batch, state.compute_sample_logits
        calls, events, scores = [], [], []

        def record(batch, full):
            mark(batch, full)
            calls.append((int(batch.num_tokens), int(batch.num_reqs), int(batch.num_tokens_after_padding),
                          bool(full), list(batch.req_ids) if path else None))
            pair = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            events.append(pair)
            pair[0].record()

        def logits(*args, **kwargs):
            out = project(*args, **kwargs)
            events[-1][1].record()
            if path:
                scores.append(out.detach().clone())
            return out

        self._autocompile_probe = mark, project, calls, events, scores, path
        timer.record_batch, state.compute_sample_logits = record, logits

    def autocompile_bench_end(self):
        mark, project, calls, events, scores, path = self._autocompile_probe
        del self._autocompile_probe
        self.model_runner.step_timing.record_batch = mark
        self.model_runner.model_state.compute_sample_logits = project
        torch.cuda.synchronize()
        if path:
            torch.save(torch.stack(scores).cpu(), path)
        return calls, [begin.elapsed_time(end) for begin, end in events]


class Engine:
    def __init__(self, args):
        tuned = args.backend == 'aiter'
        os.environ['VLLM_ROCM_USE_AITER'] = '1' if tuned else '0'
        from vllm import LLM, SamplingParams

        opts = dict(dtype='bfloat16', max_model_len=CAPACITY, max_num_seqs=max(args.batch_size),
                    max_num_batched_tokens=max(LENGTH * max(args.batch_size), CAPACITY),
                    gpu_memory_utilization=.5, kv_cache_memory_bytes=2 << 30, skip_tokenizer_init=True,
                    enable_prefix_caching=False, generation_config='vllm',
                    worker_extension_cls='llama3_vllm.WorkerProbe')
        if tuned:
            sizes = sorted({b * n for b in args.batch_size for n in (1, LENGTH)})
            opts.update(optimization_level=3, attention_config={'backend': 'ROCM_AITER_UNIFIED_ATTN'},
                        compilation_config={'cudagraph_mode': 'FULL', 'cudagraph_capture_sizes': sizes,
                                            'max_cudagraph_capture_size': max(sizes)})
        self.llm = LLM(model=str(args.checkpoint), **opts)
        self.info, = self.llm.collective_rpc('autocompile_bench_info')
        self.info.update(vllm=version('vllm'), aiter=version('amd-aiter'), options=opts)
        self.params = {n: SamplingParams(temperature=0, ignore_eos=True, max_tokens=n, detokenize=False)
                       for n in (1, SAMPLES)}

    def start(self, rows, folder):
        self.inputs = [{'prompt_token_ids': row} for row in rows]
        self.batch = len(rows)
        return {}

    def generate(self, count, trace=False, save=None):
        if trace:
            # LLM.generate can start a partial prefill while the host is
            # submitting the other rows. Queue all requests before dispatch
            # for model timings only. Level 0 leaves weights and KV resident.
            self.llm.sleep(level=0)
            self.llm.enqueue(self.inputs, sampling_params=self.params[count], use_tqdm=False)
            self.llm.collective_rpc('autocompile_bench_begin', args=(str(save) if save else None,))
            self.llm.wake_up(tags=['scheduling'])
            out = self.llm.wait_for_completion(use_tqdm=False)
        else:
            out = self.llm.generate(self.inputs, sampling_params=self.params[count], use_tqdm=False)
        ids = [list(r.outputs[0].token_ids) for r in out]
        if not trace:
            return ids
        (calls, times), = self.llm.collective_rpc('autocompile_bench_end')
        if [(n, b) for n, b, *_ in calls] != [(self.batch * LENGTH, self.batch)] + [(self.batch, self.batch)] * STEPS:
            raise RuntimeError(f'Unexpected vLLM split, padding or prefix reuse: {calls}')
        if save:
            # Internal IDs add a random suffix to the original LLM request ID.
            index = {r.request_id: i for i, r in enumerate(out)}
            order = [[index[rid.split('-')[0]] for rid in c[4]] for c in calls]
            if any(sorted(perm) != list(range(self.batch)) for perm in order):
                raise RuntimeError('No one-to-one mapping from worker logits to requests')
            self.order = order
        self.graphs = {'full': [c[3] for c in calls], 'padded_tokens': [c[2] for c in calls]}
        return ids, times


def hf_model(checkpoint):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={'': torch.device('cuda', 0)},
        attn_implementation='sdpa', use_kernels=False, local_files_only=True).eval()


class AutoCompile:
    def __init__(self, args):
        self.model = hf_model(args.checkpoint)
        self.info = dict(**device_info(), autocompile=version('phronic-autocompile'), model=type(self.model).__name__,
                         dtype=str(self.model.dtype), strict=True, dynamic=False, autotune=True, pack_weights=True)

    def start(self, rows, folder):
        b = len(rows)
        device = torch.device('cuda', 0)
        self.host = torch.tensor(rows, dtype=torch.long, pin_memory=True)
        self.ids = self.host.to(device)
        self.token = self.ids[:, :1].clone(memory_format=torch.contiguous_format)
        self.position = torch.tensor([LENGTH], device=device)
        self.history = torch.empty((SAMPLES, b), dtype=torch.long, device=device)
        self.inputs = ((self.ids, torch.arange(LENGTH, device=device)), (self.token, self.position))
        forward, self.cache = _transformers(self.model, device, CAPACITY, b)
        self.call, self.replay, self.outputs, info = compile_pair(
            forward, self.cache, self.inputs, 'autocompile', folder, pack_weights=True)
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(SAMPLES)]
        self.graphs = dict(full=[True] * SAMPLES, padded_tokens=[b * LENGTH] + [b] * STEPS)
        self.order = [list(range(b))] * SAMPLES
        return info

    def generate(self, count, trace=False, save=None):
        rewind(self.cache)
        self.ids.copy_(self.host, non_blocking=True)
        scores = []
        for i in range(count):
            if i:
                self.token.copy_(self.history[i - 1, :, None])
                self.position.fill_(LENGTH + i - 1)
            phase = int(i > 0)
            if trace:
                self.events[i][0].record()
            self.replay[phase].replay()
            if trace:
                self.events[i][1].record()
            logits = self.outputs[phase]
            torch.argmax(logits, dim=-1, out=self.history[i])
            if save:
                scores.append(logits.clone())
        ids = self.history[:count].T.cpu().tolist()
        if not trace:
            return ids
        check_cursor(self.cache, LENGTH + count - 1)
        if save:
            torch.save(torch.stack(scores).cpu(), save)
        return ids, [a.elapsed_time(b) for a, b in self.events[:count]]


def measure(runner, args, rows):
    b = len(rows)
    folder = args.output / f'b{b}'
    folder.mkdir(parents=True, exist_ok=True)
    plan = runner.start(rows, folder)
    for _ in range(2):
        runner.generate(1)
        ref = runner.generate(SAMPLES)
    if len(ref) != b or any(len(x) != SAMPLES for x in ref):
        raise RuntimeError('Incomplete generation')
    one = [[x[0]] for x in ref]
    timings = []
    changes = 0
    for trial in range(args.trials):
        row = {}
        for count in ((1, SAMPLES) if trial % 2 == 0 else (SAMPLES, 1)):
            start = time.perf_counter_ns()
            actual = runner.generate(count)
            row[f'wall_{count}_ms'] = (time.perf_counter_ns() - start) / 1e6
            changes += actual != (one if count == 1 else ref)
        timings.append(row)
    ids, _ = runner.generate(SAMPLES, trace=True, save=folder / f'{args.backend}.pt')
    trace_changes = 0
    for row in timings:
        actual, times = runner.generate(SAMPLES, trace=True)
        trace_changes += actual != ids
        if len(times) != SAMPLES or min(times) <= 0:
            raise RuntimeError('Missing events for a generation step')
        row.update(prefill_ms=times[0], decode_ms=statistics.mean(times[1:]), steps_ms=times)
    median = {k: statistics.median(r[k] for r in timings) for k in timings[0] if k != 'steps_ms'}
    print('plan result ms', args.backend, b, median, 'changed wall/trace calls', changes, trace_changes, flush=True)
    return dict(batch=b, prompt_ids=rows, generated_ids=ids, order=runner.order,
                plan=plan, graphs=runner.graphs, calls_differing_from_warmup=changes,
                fixed_batches_differing_from_reference=trace_changes, trials=timings, median=median)


def verify(args):
    model = hf_model(args.checkpoint)
    doc = dict(**device_info(), parameters=model.num_parameters(), layers=model.config.num_hidden_layers, runs=[])
    for name in args.verify:
        result = json.loads((args.output / f'{name}.json').read_text())
        if result['info']['uuid'] != doc['uuid']:
            raise RuntimeError('Different physical GPUs')
        for run in result['runs']:
            b = run['batch']
            raw = torch.load(args.output / f'b{b}' / f'{name}.pt', map_location='cpu', weights_only=True)
            # Restore public request order even when the scheduler permutes rows.
            logits = raw[torch.arange(SAMPLES)[:, None], torch.tensor(run['order']).argsort(-1)].cuda()
            del raw
            device = logits.device
            x = torch.tensor(run['prompt_ids'], device=device)
            ids = torch.tensor(run['generated_ids'], device=device)
            step, cache = _transformers(model, device, CAPACITY, b)
            ref = [step(x, torch.arange(LENGTH, device=device))]
            for i in range(STEPS):
                ref.append(step(ids[:, i:i+1].contiguous(), torch.tensor([LENGTH + i], device=device)))
            check_cursor(cache, LENGTH + STEPS)
            expected = torch.stack(ref)
            metrics = dict(backend=name, batch=b, prefill=compare(logits[0], expected[0]),
                           decode=compare(logits[1:], expected[1:]),
                           sampled_argmax_matches=(logits.argmax(-1).T == ids).sum().item())
            doc['runs'].append(metrics)
            print('plan verification', metrics, flush=True)
    (args.output / 'verification.json').write_text(json.dumps(doc, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('backend', choices=['vllm', 'aiter', 'autocompile', 'verify'])
    p.add_argument('--batch-size', nargs='+', type=int, default=[1, 8, 32])
    p.add_argument('--trials', type=int, default=8)
    p.add_argument('--verify', nargs='+', default=['vllm', 'aiter', 'autocompile'])
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.backend == 'verify':
        with torch.inference_mode():
            return verify(args)
    tokenizer = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json'))
    rows = [tokenizer.encode(prompt(101 + i), add_special_tokens=False).ids for i in range(max(args.batch_size))]
    if any(len(row) != LENGTH for row in rows):
        raise ValueError('Expected 64-token prompts')
    native = args.backend == 'autocompile'
    runner = AutoCompile(args) if native else Engine(args)
    doc = dict(backend=args.backend, info=runner.info, runs=[])
    print('plan engine', runner.info, flush=True)
    if native:
        torch.cuda.synchronize()
    with torch.inference_mode(native), torch.cuda.stream(torch.cuda.Stream()) if native else nullcontext():
        for b in args.batch_size:
            result = measure(runner, args, rows[:b])
            doc['runs'].append(result)
            (args.output / f'{args.backend}.json').write_text(json.dumps(doc, indent=2))


if __name__ == '__main__':
    main()
