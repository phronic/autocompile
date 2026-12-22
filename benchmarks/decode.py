"""BF16 decode, warm synchronized calls and HIP graphs (microseconds per invocation).

Run on an idle MI325X. --custom also needs the MiMo SGLang tree and AITER
on PYTHONPATH; neither is used by the compiler. The projection benchmarks
rotate through > 256 MiB of distinct weights per graph, like a stack of layers.
Optional full forwards: --cases llama (Transformers, random weights, no cache)
or --cases dflash --checkpoint /path/to/MiMo-V2.6-Flash-RL/dflash (needs the
trained mask and the parent checkpoint's embedding shard; uses safetensors).
"""

import argparse
import copy
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

import autocompile


class Block(nn.Module):
    def __init__(self, batch):
        super().__init__()
        self.pre = nn.RMSNorm(2048, eps=1e-6)
        self.q = nn.Linear(2048, 2048, bias=False)
        self.k = nn.Linear(2048, 512, bias=False)
        self.v = nn.Linear(2048, 512, bias=False)
        self.out = nn.Linear(2048, 2048, bias=False)
        self.post = nn.RMSNorm(2048, eps=1e-6)
        self.gate = nn.Linear(2048, 6144, bias=False)
        self.up = nn.Linear(2048, 6144, bias=False)
        self.down = nn.Linear(6144, 2048, bias=False)
        self.register_buffer('keys', torch.randn(batch, 4, 128, 128))
        self.register_buffer('values', torch.randn(batch, 4, 128, 128))

    def forward(self, x, pos, cos, sin):
        def rotate(y):
            return y * cos + torch.cat((-y[..., 64:], y[..., :64]), -1) * sin

        h = self.pre(x)
        q = rotate(self.q(h).view(-1, 16, 1, 128))
        k = rotate(self.k(h).view(-1, 4, 1, 128))
        self.keys.index_copy_(2, pos, k)
        self.values.index_copy_(2, pos, self.v(h).view(-1, 4, 1, 128))
        y = F.scaled_dot_product_attention(q, self.keys, self.values, enable_gqa=True)
        x = x + self.out(y.reshape(-1, 2048))
        h = self.post(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Decoder(nn.Module):
    def __init__(self, batch):
        super().__init__()
        self.embed = nn.Embedding(32768, 2048)
        self.layers = nn.ModuleList(Block(batch) for _ in range(4))
        self.norm = nn.RMSNorm(2048, eps=1e-6)
        self.head = nn.Linear(2048, 32768, bias=False)

    def forward(self, ids, pos, cos, sin):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, pos, cos, sin)
        return self.head(self.norm(x))


def project(x, w):
    return F.linear(x, w)


def draft(emb, hidden, ge, gh, w):
    e = F.rms_norm(emb, (4096,), ge, eps=1e-6)
    h = F.rms_norm(hidden, (4096,), gh, eps=1e-6)
    return F.linear(torch.cat((e, h), -1), w)


def swa(q, k, v, slots, allowed, bias):
    def expand(cache):
        x = cache[slots].transpose(0, 1).unsqueeze(0)
        return x[:, :, None].expand(1, 2, 8, *x.shape[2:]).reshape(1, 16, *x.shape[2:])

    q = q.transpose(0, 1).unsqueeze(0)
    scores = (q.float() @ expand(k).float().transpose(-1, -2)) * (192 ** -0.5)
    scores = scores.masked_fill(~allowed, -torch.inf)
    sinks = bias.view(1, 16, 1, 1).expand(*scores.shape[:-1], 1)
    p = torch.cat((scores, sinks), -1).softmax(-1)
    y = (p[..., :-1] @ expand(v).float()).to(q.dtype)
    return y.transpose(1, 2).reshape(-1, 2048)


def workload(case, rows, custom, checkpoint=None):
    if case == 'dflash':
        import dflash
        return dflash.workload(checkpoint, rows)
    if case == 'llama':
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(hidden_size=2048, num_hidden_layers=4, num_attention_heads=16,
                          num_key_value_heads=4, intermediate_size=6144, vocab_size=32768,
                          use_cache=False, attn_implementation='sdpa')
        model = LlamaForCausalLM(cfg).eval().to(device='cuda', dtype=torch.bfloat16)
        return model, [(torch.randint(32768, (1, rows), device='cuda'),)], None
    if case == 'decoder':
        model = Decoder(rows).eval().to(device='cuda', dtype=torch.bfloat16)
        phase = torch.randn(128, device='cuda', dtype=torch.bfloat16)
        args = (torch.randint(32768, (rows,), device='cuda'),
                torch.tensor([127], device='cuda'), phase.cos(), phase.sin())
        return model, [args], None

    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)

    if case == 'swa':
        # MiMo-V2.6 per-rank window: 128 previous tokens plus self.
        keys = 128 + rows
        slots = torch.randperm(2 * keys, device='cuda', dtype=torch.int32)[:keys]
        pos = torch.arange(keys, device='cuda')
        distance = pos[-rows:, None] - pos
        args = (rand(rows, 16, 192), rand(2 * keys, 2, 192), rand(2 * keys, 2, 128),
                slots, (distance >= 0) & (distance <= 128), rand(16).float())
        ref = None
        if custom:
            from sglang.kernels.ops.attention.mimo_verify_attn import VerifyAttnWorkspace
            ws = VerifyAttnWorkspace(max_bs=1, max_q=rows, device=args[0].device, nq=16)
            qo = torch.tensor([0, rows], device='cuda', dtype=torch.int32)
            kv = torch.tensor([0, keys], device='cuda', dtype=torch.int32)

            def ref(q, k, v, slots, allowed, bias):
                return ws.run(q=q, k_cache=k, v_cache=v, qo_indptr=qo, kv_indptr=kv,
                              kv_indices=slots, cache_loc=None, sinks=bias, bs=1, max_q_len=rows,
                              nq=16, nkv=2, sliding_window=128, sm_scale=192 ** -0.5,
                              append_extend_kv=False)
        return swa, [args] * 16, ref

    k = 8192 if case == 'draft' else int(case)
    count = (320 << 20) // (2 * k * 4096)
    ws = [rand(4096, k).mul_(1 / math.sqrt(k)) for _ in range(count)]
    ref = None
    if case == 'draft':
        args = (rand(rows, 4096), rand(rows, 4096), rand(4096), rand(4096))
        if custom:
            from sglang.kernels.ops.attention import mimo_eh
            packed = {w: mimo_eh.pack_eh_weight(w) for w in ws}

            def ref(e, h, ge, gh, w):
                return mimo_eh.run_mimo_eh(e, h, ge, gh, packed[w], eps=1e-6)
        fn = draft
    else:
        args = (rand(rows, k),)
        if custom:
            from sglang.kernels.ops.kimi.decode_gemv import gemv as ref
        fn = project
    return fn, [(*args, w) for w in ws], ref


def samples(runners, rounds, repeat, graph):
    stream = torch.cuda.current_stream()
    elapsed = {label: [] for label in runners}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    labels = list(runners)
    for i in range(rounds + 2):
        for label in labels:
            run = runners[label]
            stream.synchronize()
            if graph:
                start.record()
                for _ in range(repeat):
                    run()
                end.record()
                end.synchronize()
                us = start.elapsed_time(end) * 1000 / repeat
            else:
                t = time.perf_counter_ns()
                run()
                stream.synchronize()
                us = (time.perf_counter_ns() - t) / 1000
            if i >= 2:
                elapsed[label].append(us)
        labels = labels[1:] + labels[:1]
    return elapsed


def benchmark(case, rows, custom, rounds, checkpoint=None, compare_static=False):
    torch.manual_seed(1829)
    eager, inputs, reference = workload(case, rows, custom, checkpoint)
    reports = []
    models = {
        'inductor': torch.compile(copy.deepcopy(eager), fullgraph=True, dynamic=False),
        'hip': autocompile.compile(copy.deepcopy(eager), strict=True, dynamic=False, report=reports.append),
    }
    if compare_static:
        models['fixed'] = autocompile.compile(copy.deepcopy(eager), strict=True, dynamic=False, autotune=False)
    if reference:
        models['custom'] = reference
    print(f'{case} rows={rows} rotation={len(inputs)}', flush=True)

    def values(outputs):
        return torch.stack([y.logits if case == 'llama' else y for y in outputs]).float()

    expected = values([eager(*args) for args in inputs])
    # BF16-to-BF16 differences compound over a stack of layers. Compare each
    # full transformer (including eager) to the same FP32 forward instead.
    full = None
    if case in ('llama', 'dflash'):
        full = copy.deepcopy(eager).float()
        args = (x.float() if x.is_floating_point() else x for x in inputs[0])
        truth = values([full(*args)])
        baseline = (expected - truth).norm(dim=-1)
        print(f'  eager vs FP32: relative L2 {(baseline.norm() / truth.norm()).item():.6f}')
    stream = torch.cuda.current_stream()
    graphs = {}
    for name, fn in models.items():
        for _ in range(3):
            fn(*inputs[0])
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            outputs = [fn(*args) for args in inputs]
        g.replay()
        # The hand-tuned draft folds the RMS factors through the dot product;
        # it does not round at the same BF16 boundaries as PyTorch.
        actual = values(outputs)
        diff = actual - expected
        rel = (diff.norm() / expected.norm()).item()
        peak = diff.abs().max().item()
        print(f'  {name}: relative L2 {rel:.6f}, max abs {peak:.6f}', flush=True)
        if full is not None:
            error = (actual - truth).norm(dim=-1)
            print(f'    vs FP32: relative L2 {(error.norm() / truth.norm()).item():.6f}', flush=True)
            if not (error.norm() <= 1.1 * baseline.norm() and (error <= 1.5 * baseline).all()):
                raise AssertionError(f'{name} exceeds eager BF16 error budget against FP32')
            if case == 'dflash':
                import dflash
                dflash.check_cache(fn, eager, full, inputs[0][2])
        elif not (rel < 0.012 and peak < 0.08):
            raise AssertionError(f'{name} differs from eager (relative L2 limit 0.012, peak limit 0.08)')
        graphs[name] = g
    assert len(reports) == 1, reports
    print(' ', reports[0].source, len(reports[0].kernels), 'launches', reports[0].schedules, flush=True)
    calls = {name: (lambda f=fn: f(*inputs[0])) for name, fn in models.items()}
    for label, runs, divisor in (
        ('call', samples(calls, rounds, 1, False), 1),
        ('graph', samples({k: g.replay for k, g in graphs.items()}, rounds, 8, True), len(inputs)),
    ):
        for name, times in runs.items():
            q1, med, q3 = statistics.quantiles(times, n=4, method='inclusive')
            print(f'  {label:5} {name:9} {med/divisor:7.2f} us [{q1/divisor:.2f}, {q3/divisor:.2f}]')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = ['1024', '2048', 'draft', 'swa', 'decoder']
    parser.add_argument('--cases', nargs='+', choices=cases + ['llama', 'dflash'], default=cases)
    parser.add_argument('--checkpoint', help='MiMo-V2.6 DFlash checkpoint directory')
    parser.add_argument('--rows', nargs='+', type=int, default=[1, 4])
    parser.add_argument('--rounds', type=int, default=21)
    parser.add_argument('--custom', action='store_true')
    parser.add_argument('--compare-static', action='store_true',
                        help='also run native HIP with event-based schedule selection disabled')
    opts = parser.parse_args()
    if 'dflash' in opts.cases and not opts.checkpoint:
        parser.error('pass --checkpoint for the dflash case')
    if opts.rounds < 2 or min(opts.rows) < 1:
        parser.error('use at least 2 rounds and positive row counts')
    if 'swa' in opts.cases and max(opts.rows) > 16:
        parser.error('the SWA workspace supports at most 16 queries')
    if opts.custom:
        if {'1024', '2048'}.intersection(opts.cases) and max(opts.rows) > 4:
            parser.error('the custom GEMV supports at most 4 rows')
        if 'draft' in opts.cases and max(opts.rows) > 144:
            parser.error('the custom draft projection supports at most 144 rows')
    print(torch.__version__, torch.cuda.get_device_properties(0))
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in opts.cases:
            for rows in opts.rows:
                benchmark(case, rows, opts.custom, opts.rounds, opts.checkpoint, opts.compare_static)


if __name__ == '__main__':
    main()
