"""Paired BF16 HIP-graph timings for AITER and the same callable under autocompile.compile."""

import argparse
import json
import os
import statistics
from importlib.metadata import version
from pathlib import Path

import aiter
import torch

import autocompile


def norm(x, w):
    return aiter.rms_norm(x, w, 1e-5)


def addnorm(x, r, w):
    y, s = torch.empty_like(x), torch.empty_like(x)
    aiter.rmsnorm2d_fwd_with_add(y, x, r, s, w, 1e-5)
    return y, s


def gate(a):
    y = a.new_empty((a.shape[0], a.shape[1] // 2))
    aiter.silu_and_mul(y, a)
    return y


def chain(a, scale, r, w):
    return addnorm(gate(a) * scale, r, w)


def rotate(q, k, pos, cos, sin):
    aiter.rotary_embedding_fwd(pos, q, k, 128, cos, sin, True, False)
    return q, k


def flash(q, k, v):
    return aiter.flash_attn_func(q, k, v, causal=True)


def clients():
    # When launched under a single-GPU lease, check for additional KFD
    # clients before and after each timed interval. Never assume exclusivity.
    gpu = os.environ.get('KFD_DEVICE')
    if not gpu:
        return None
    live = {}
    for p in Path('/sys/class/kfd/kfd/proc').glob('*/vram_' + gpu):
        try:
            n = int(p.read_text())
        except FileNotFoundError:
            continue
        if n:
            live[p.parent.name] = n
    return live


def compare(actual, expected):
    errors = []
    if isinstance(actual, torch.Tensor):
        actual, expected = (actual,), (expected,)
    for x, y in zip(actual, expected, strict=True):
        if (x.shape, x.dtype) != (y.shape, y.dtype):
            raise AssertionError('Output shape or dtype changed')
        ref = y.float()
        d = x.float() - ref
        rel = (d.norm() / ref.norm()).item()
        peak = d.abs().max().item()
        if not (rel < .012 and peak < .08):
            raise AssertionError(f'BF16 mismatch: relative L2 {rel}, max absolute {peak}')
        errors.append([rel, peak])
    return errors


def capture(fn, args, count):
    for _ in range(4):
        fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(count):
            out = fn(*args)
    graph.instantiate()
    graph.replay()
    return graph, out


def prepare(fn, args, size):
    unroll = (4 if size == 256 else 2) if fn is flash else 32
    other = args if fn is not rotate else (args[0].clone(), args[1].clone(), *args[2:])
    plans = []
    native = autocompile.compile(fn, dynamic=False, strict=True, report=plans.append)
    expected, actual = fn(*args), native(*other)
    errors = compare(actual, expected)
    plan, = plans
    if plan.backend != 'hip' or not plan.converted_ops:
        raise RuntimeError(f'No native conversion: {plan}')
    if fn is rotate:
        # Check arbitrary angles first, then rotate by pi/2 during timing so
        # thousands of in-place applications do not change the input norm.
        args[3].zero_()
        args[4].fill_(1.)
    a, y0 = capture(fn, args, unroll)
    b, y1 = capture(native, other, unroll)
    replay_errors = compare(y1, y0)
    info = dict(op=fn.__name__, rows=size, shapes=[list(x.shape) for x in args], kernels=plan.kernels,
                converted_ops=plan.converted_ops, errors=errors, replay_errors=replay_errors,
                unroll=unroll, loops=2 if fn is flash else 4)
    return info, (a, b), (args, other, y0, y1, native)


def measure(info, graphs, keep_alive, trials):
    # Pre-create events and queue alternating orders without any intervening
    # synchronization. Multiple calls per graph amortize the replay itself.
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(trials)]
    for g in (*graphs, *reversed(graphs)):
        g.replay()
    for row in events:
        for e in row:
            e.record()
    torch.cuda.synchronize()
    before = clients()
    for i, (a, b, c) in enumerate(events):
        first, second = graphs if i % 2 == 0 else graphs[::-1]
        a.record()
        for _ in range(info['loops']):
            first.replay()
        b.record()
        for _ in range(info['loops']):
            second.replay()
        c.record()
    torch.cuda.synchronize()
    after = clients()
    clean = None if before is None else len(before) == len(after) == 1 and before.keys() == after.keys()
    us = 1000 / (info['loops'] * info['unroll'])
    samples = []
    for i, (a, b, c) in enumerate(events):
        row = [a.elapsed_time(b)*us, b.elapsed_time(c)*us]
        samples.append(row if i % 2 == 0 else row[::-1])
    x, y = map(statistics.median, zip(*samples))
    paired = [a / b for a, b in samples]
    lo, _, hi = statistics.quantiles(paired, n=4)
    print(f"{info['op']:>8} {info['rows']:4d}: AITER {x:8.4f} us  AutoCompile {y:8.4f} us  "
          f'{x/y:.3f}x  paired IQR [{lo:.3f}, {hi:.3f}]  clean={clean}', flush=True)
    return dict(**info, baseline_us=x, autocompile_us=y, speedup=x/y, paired_median=statistics.median(paired),
                paired_iqr=[lo, hi], clean=clean, clients=[before, after], raw=samples)


def cases(selected):
    gen = torch.Generator(device='cuda').manual_seed(12489)

    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16, generator=gen)

    for n in (1, 8, 32):
        x, r, w = rand(n, 4096), rand(n, 4096), rand(4096)
        phase = rand(1024, 64)
        for fn, args in ((norm, (x, w)), (addnorm, (x, r, w)), (gate, (rand(n, 28672),)),
                         (rotate, (rand(n, 4096), rand(n, 1024), torch.arange(n, device='cuda') + 59,
                                   phase.cos(), phase.sin())),
                         (chain, (rand(n, 8192), rand(n, 1).sigmoid(), r, w))):
            if fn.__name__ in selected:
                yield prepare(fn, args, n)
    if 'flash' in selected:
        for n in (256, 1024):
            yield prepare(flash, (rand(1, n, 32, 128), rand(1, n, 8, 128), rand(1, n, 8, 128)), n)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = ('norm', 'addnorm', 'gate', 'rotate', 'chain', 'flash')
    parser.add_argument('--ops', nargs='+', choices=ops, default=ops)
    parser.add_argument('--trials', type=int, default=21)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.trials < 3:
        parser.error('--trials must be at least 3')
    env = dict(torch=torch.__version__, device=torch.cuda.get_device_name(), aiter=version('amd-aiter'),
               autocompile=autocompile.__version__, dtype='bfloat16')
    print(env, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        runs = list(cases(args.ops))
        results = [measure(*run, args.trials) for run in runs]
    if args.output:
        args.output.write_text(json.dumps(dict(environment=env, results=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
