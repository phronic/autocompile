"""Paired BF16 benchmark for the original Meta-Llama-3-8B-Instruct checkpoint.

Run `python benchmarks/llama3.py CHECKPOINT OUTPUT` on a single ROCm device.
Requires Transformers, tokenizers, accelerate, and PyTorch with raw_cuda_graph.
Both backends compile the same HF forward including StaticCache updates. The
measured inputs follow eager greedy predictions, even when BF16 argmax differs.
"""

import argparse
import ctypes
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from torch._inductor.utils import run_and_get_code

import autocompile
from autocompile.collectives import torch_hip
from mimo_decode import _transformers


STEPS = 32
CAPACITY = 128
BACKENDS = ('inductor', 'autocompile')


def prompt(n):
    return (
        '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'
        'I am teaching a class about prime numbers. Explain how to determine whether '
        f'{n} is prime by checking possible divisors. Work through the calculation '
        'step by step and end with a clear conclusion. Use language suitable for beginners. '
        'Include the smallest possible factor if you find one.'
        '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
    )


def rewind(cache):
    # Prefill overwrites every unmasked slot, including after graph replay.
    for layer in cache.layers:
        layer.cumulative_length.zero_()


def check_cursor(cache, expected):
    cursors = torch.stack([layer.cumulative_length for layer in cache.layers])
    if not (cursors == expected).all().item():
        raise RuntimeError(f'Expected {expected} cached tokens per layer, got {cursors.tolist()}')


def dump_graph(graph, path):
    # Count kernel nodes on the graph we actually replayed. ROCTracer can
    # silently omit dispatches for long HIP graphs. DOT includes launch grids.
    hip = torch_hip()
    raw = ctypes.c_void_p(graph.raw_cuda_graph())
    count = ctypes.c_size_t()
    if hip.hipGraphGetNodes(raw, None, ctypes.byref(count)):
        raise RuntimeError('hipGraphGetNodes failed to count nodes')
    nodes = (ctypes.c_void_p * count.value)()
    if hip.hipGraphGetNodes(raw, nodes, ctypes.byref(count)):
        raise RuntimeError('hipGraphGetNodes failed to enumerate nodes')
    kinds = Counter()
    for node in nodes:
        kind = ctypes.c_int()
        if hip.hipGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(kind)):
            raise RuntimeError('hipGraphNodeGetType failed')
        kinds[kind.value] += 1
    if hip.hipGraphDebugDotPrint(raw, bytes(path), 1 << 2):  # hipGraphDebugDotFlagsKernelNodeParams
        raise RuntimeError('hipGraphDebugDotPrint failed')
    return dict(gpu_kernels=kinds[0], graph_nodes=count.value)  # hipGraphNodeTypeKernel = 0


def compile_pair(forward, cache, inputs, backend, out, *, pack_weights=False):
    reports = []
    if backend == 'inductor':
        call = torch.compile(forward, fullgraph=True, dynamic=False)
    else:
        call = autocompile.compile(forward, strict=True, dynamic=False, report=reports.append, pack_weights=pack_weights)
    phases = ('prefill', 'decode')
    info = {phase: {} for phase in phases}

    def first_calls():
        rewind(cache)
        torch.cuda.synchronize()
        for phase, args in zip(phases, inputs):
            start = time.perf_counter()
            call(*args)
            torch.cuda.synchronize()
            info[phase]['first_call_s'] = time.perf_counter() - start
            print('compiled', backend, phase, info[phase], flush=True)

    if backend == 'inductor':
        _, sources = run_and_get_code(first_calls)
        for phase, source in zip(phases, sources, strict=True):
            (out / f'{phase}.inductor.py').write_text(source)
    else:
        first_calls()
        for phase, plan in zip(phases, reports, strict=True):
            if plan.backend != 'hip':
                raise RuntimeError(plan.reason)
            (out / f'{phase}.autocompile.hip').write_bytes(plan.source.read_bytes())
            info[phase].update(plan=dict(Counter(plan.kernels)), schedules=plan.schedules,
                               workspace_bytes=plan.workspace_bytes, packed_bytes=plan.packed_bytes)
    for _ in range(2):
        rewind(cache)
        for args in inputs:
            call(*args)
    rewind(cache)
    graphs = []
    outputs = []
    for args in inputs:
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs.append(call(*args))
        graph.instantiate()
        graphs.append(graph)
        graph.replay()
    check_cursor(cache, inputs[0][0].shape[1] + 1)
    return call, graphs, outputs, info


def compare(logits, reference):
    actual, expected = logits.float(), reference.float()
    cos = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
    if not (cos > .99).all().item():
        raise RuntimeError(f'Logit check failed: minimum cosine {cos.min().item()}')
    return dict(min_cosine=cos.min().item(), mean_cosine=cos.mean().item(),
                max_abs=(actual - expected).abs().max().item(),
                argmax_matches=(actual.argmax(-1) == expected.argmax(-1)).sum().item(), rows=cos.numel())


def paired(model, ids, trials, out):
    batch, length = ids.shape
    device = ids.device
    positions = torch.arange(length, device=device)
    token = torch.empty((batch, 1), device=device, dtype=torch.long)
    position = torch.full((1,), length, device=device, dtype=torch.long)
    inputs = ((ids, positions), (token, position))
    out.mkdir(parents=True, exist_ok=True)
    eager, eager_cache = _transformers(model, device, CAPACITY, batch)
    reference = [eager(ids, positions)]
    for i in range(STEPS):
        token.copy_(reference[-1].argmax(-1, keepdim=True))
        position.fill_(length + i)
        reference.append(eager(token, position))
    check_cursor(eager_cache, length + STEPS)
    reference = torch.stack(reference)
    teacher = reference.argmax(-1, keepdim=True)
    del eager, eager_cache
    calls, graphs, caches, outputs, results = {}, {}, {}, {}, {}
    for name in BACKENDS:
        forward, caches[name] = _transformers(model, device, CAPACITY, batch)
        token.copy_(teacher[0])
        position.fill_(length)
        calls[name], graphs[name], outputs[name], results[name] = compile_pair(
            forward, caches[name], inputs, name, out)
        results[name]['trials'] = []

    def step(name, phase, replay):
        if replay:
            graphs[name][phase].replay()
            return outputs[name][phase]
        return calls[name](*inputs[phase])

    def feed(i):
        token.copy_(teacher[i])
        position.fill_(length + i)

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(STEPS + 1)]

    def measure(name, replay):
        rewind(caches[name])
        torch.cuda.synchronize()
        start = time.perf_counter()
        if replay:
            events[0][0].record()
        step(name, 0, replay)
        if replay:
            events[0][1].record()
        torch.cuda.synchronize()
        boundary = time.perf_counter()
        for i in range(STEPS):
            feed(i)
            if replay:
                events[i + 1][0].record()
            step(name, 1, replay)
            if replay:
                events[i + 1][1].record()
        torch.cuda.synchronize()
        end = time.perf_counter()
        check_cursor(caches[name], length + STEPS)
        if replay:
            times = [a.elapsed_time(b) for a, b in events]
            return {'prefill_gpu_ms': times[0], 'decode_gpu_ms': statistics.mean(times[1:])}
        return {'prefill_call_ms': (boundary - start) * 1000,
                'decode_loop_ms_per_step': (end - boundary) * 1000 / STEPS}

    for name in BACKENDS:
        for replay, mode in ((False, 'direct'), (True, 'graph')):
            rewind(caches[name])
            observed = [step(name, 0, replay).clone()]
            for i in range(STEPS):
                feed(i)
                observed.append(step(name, 1, replay).clone())
            check_cursor(caches[name], length + STEPS)
            logits = torch.stack(observed)
            results[name][mode] = compare(logits, reference)
            if replay:
                results[name]['teacher_forced_ids'] = logits.argmax(-1).T.tolist()
            del observed, logits
        print('verified', name, results[name]['graph'], flush=True)

    for trial in range(trials + 1):
        for name in (BACKENDS if trial % 2 == 0 else reversed(BACKENDS)):
            row = {**measure(name, False), **measure(name, True)}
            if trial:
                results[name]['trials'].append(row)

    for name in BACKENDS:
        result = results[name]
        rows = result['trials']
        result['median'] = {k: statistics.median(v[k] for v in rows) for k in rows[0]}
        print('graph us', batch, name, result['median'], flush=True)
        rewind(caches[name])
        greedy = [step(name, 0, True).argmax(-1, keepdim=True)]
        for i in range(STEPS):
            token.copy_(greedy[-1])
            position.fill_(length + i)
            greedy.append(step(name, 1, True).argmax(-1, keepdim=True))
        check_cursor(caches[name], length + STEPS)
        greedy = torch.stack(greedy)
        result['greedy_ids'] = greedy.squeeze(-1).T.tolist()
        result['greedy_exact_sequences'] = (greedy == teacher).all(0).sum().item()
        for phase, graph in zip(('prefill', 'decode'), graphs[name]):
            result[phase].update(dump_graph(graph, out / f'{phase}.{name}.dot'))
            graph.reset()
    return dict(batch=batch, prompt_ids=ids.tolist(), eager_ids=teacher.squeeze(-1).T.tolist(), **results)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--batch-size', nargs='+', type=int, default=[1, 8, 32])
    p.add_argument('--trials', type=int, default=8)
    args = p.parse_args()
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, device_map={'': device}, attn_implementation='sdpa',
        local_files_only=True).eval()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json'))
    rows = [tokenizer.encode(prompt(101 + i), add_special_tokens=False).ids for i in range(max(args.batch_size))]
    if any(len(row) != 64 for row in rows):
        raise ValueError('Expected 64-token Llama 3 prompts')
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, hip=torch.version.hip,
                  transformers=transformers.__version__, model=type(model).__name__, dtype=str(model.dtype),
                  layers=model.config.num_hidden_layers, parameters=model.num_parameters(), capacity=CAPACITY,
                  prompt_tokens=64, steps=STEPS, trials=args.trials, example=prompt(101), runs=[])
    print(json.dumps(report), flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        for batch in args.batch_size:
            print('starting batch', batch, flush=True)
            ids = torch.tensor(rows[:batch], dtype=torch.long, device=device)
            result = paired(model, ids, args.trials, args.output / f'b{batch}')
            result['eager_text'] = tokenizer.decode(result['eager_ids'][0])
            for name in BACKENDS:
                result[name]['example_text'] = tokenizer.decode(result[name]['greedy_ids'][0])
            report['runs'].append(result)
            (args.output / 'measurements.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
