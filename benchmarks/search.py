"""Compare warm callable latency, including dispatch, separately from selection timings."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import autocompile


def features(x, shift):
    t = (x + shift).tanh()
    return t, t * t + t, t.cos() - t


def energy(x):
    u = x * 0.25 + 1.0
    return (u * u).mean(dim=0) + 0.125


def panels(left, right):
    return left @ right


def cases():
    gen = torch.Generator(device='cuda').manual_seed(274)

    def rand(*shape):
        return torch.randn(*shape, device='cuda', generator=gen) * 0.125

    yield features, (rand(1021, 513).t(), rand(1021))
    yield energy, (rand(257, 4093),)
    yield panels, (rand(5, 1, 97, 71).transpose(-1, -2), rand(1, 3, 103, 97).transpose(-1, -2))


def measure(fn, args, trials, repeats):
    plans = []
    runners = {
        'autocompile': autocompile.compile(fn, dynamic=False, report=plans.append),
        'inductor': torch.compile(fn, fullgraph=True, dynamic=False),
    }
    ref = fn(*args)
    cold_ms = {}
    for name, runner in runners.items():
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        actual = runner(*args)
        torch.cuda.synchronize()
        cold_ms[name] = (time.perf_counter_ns() - start) * 1e-6
        torch.testing.assert_close(actual, ref, check_stride=True, rtol=2e-5, atol=1e-5)
    plan, = plans
    if not {'hip', 'inductor'} <= plan.timings_us.keys():
        raise RuntimeError(f'{fn.__name__}: incomplete competition: {plan.reason}')
    if plan.winner != min(plan.timings_us, key=plan.timings_us.get):
        raise RuntimeError('wrong winner')
    # Change the data *after* tuning. The chosen plan must still use live inputs.
    args[0].neg_()
    ref = fn(*args)
    for runner in runners.values():
        torch.testing.assert_close(runner(*args), ref, check_stride=True, rtol=2e-5, atol=1e-5)
        for _ in range(5):
            runner(*args)
    samples = {name: [] for name in runners}
    for i in range(trials):
        for name in (reversed(runners) if i % 2 else runners):
            runner = runners[name]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                runner(*args)
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) * 1e-3 / repeats)
    median = {name: statistics.median(data) for name, data in samples.items()}
    return dict(name=fn.__name__, shapes=[list(x.shape) for x in args], winner=plan.winner,
                selection_us=plan.timings_us, compile_and_first_call_ms=cold_ms,
                warm_us=median, speedup=median['inductor'] / median['autocompile'],
                kernels=plan.kernels, schedules=plan.schedules, samples_us=samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=11)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.trials < 3 or args.repeats < 1:
        parser.error('need at least 3 trials and 1 repeat')
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error('requires ROCm PyTorch and an AMD GPU')
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  autocompile=autocompile.__version__, trials=args.trials, repeats=args.repeats, cases=[])
    for fn, inputs in cases():
        timing = measure(fn, inputs, args.trials, args.repeats)
        result['cases'].append(timing)
        print(json.dumps({k: v for k, v in timing.items() if k != 'samples_us'}), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
