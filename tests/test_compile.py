import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

import autocompile


class GatedNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(35, 47)
        self.up = nn.Linear(35, 47)
        self.down = nn.Linear(47, 35)
        self.norm = nn.LayerNorm(35)
        self.head = nn.Linear(35, 19)

    def forward(self, x, *, scale=1.0):
        y = self.down(F.silu(self.gate(x)) * self.up(x))
        z = self.norm(x + y)
        logits = self.head(z) * scale
        return logits, logits[:, 2::3], z.t()


class PortableTest(unittest.TestCase):
    def test_dynamic_autograd_preserves_parameters(self):
        def loss(x, w):
            return ((x @ w).sin() + x).sum()

        reports = []
        compiled = autocompile.compile(loss, dynamic=True, report=reports.append)
        for rows in (3, 7):
            x = torch.linspace(-1, 1, rows * 4).reshape(rows, 4)
            w = torch.eye(4, requires_grad=True)
            actual, expected = compiled(x, w), loss(x, w)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, w), torch.autograd.grad(expected, w))
        self.assertEqual(reports[0].backend, "inductor")

    def test_strict_never_runs_cpu_as_hip(self):
        f = autocompile.compile(lambda x: x.sin(), strict=True)
        with self.assertRaisesRegex(RuntimeError, "ROCm device"):
            f(torch.ones(2))


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm required")
class HipTest(unittest.TestCase):
    @torch.inference_mode()
    def test_live_weights_odd_tiles_and_view_results(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            base = GatedNetwork().eval()
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            ref = copy.deepcopy(base).to("cuda", dtype)
            reports = []
            model = autocompile.compile(copy.deepcopy(ref), strict=True, report=reports.append)
            x = torch.linspace(-1, 1, 19 * 70, device="cuda", dtype=dtype).view(19, 70)[:, 1::2]
            first = model(x, scale=0.25)
            want = ref(x, scale=0.25)
            ref.head.bias.add_(1)
            model.load_state_dict(ref.state_dict())
            second = model(x, scale=0.25)
            tol = {torch.float32: 2e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
            torch.testing.assert_close(first, want, atol=tol, rtol=tol, check_stride=True)
            torch.testing.assert_close(second, ref(x, scale=0.25), atol=tol, rtol=tol)
            second[1].zero_()
            self.assertTrue(torch.equal(second[0][:, 2::3], torch.zeros_like(second[1])))
            self.assertEqual(len(reports), 1)
            self.assertIn("project+swiglu", reports[0].kernels)

    @torch.inference_mode()
    def test_grouped_projections_keep_ragged_head_boundaries(self):
        def heads(x, wq, wk, wv, bias):
            q = x @ wq.t()
            k = F.linear(x, wk, bias)
            v = F.linear(x, wv)
            return q, k, v

        gen = torch.Generator(device="cuda").manual_seed(56)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.bfloat16) / 8

        reports = []
        compiled = autocompile.compile(heads, strict=True, report=reports.append)
        weights = (rand(67, 65), rand(33, 65), rand(37, 65), rand(33))
        for rows in (17, 1, 1):
            x = rand(rows, 65)
            torch.testing.assert_close(compiled(x, *weights), heads(x, *weights), atol=0.002, rtol=0.02)
            weights[1].neg_()
        self.assertEqual(len(reports), 2)
        self.assertTrue(all("project[3]" in report.kernels for report in reports))

    @torch.inference_mode()
    def test_prompt_row_demand_respects_mutations_and_observed_views(self):
        def head(x, w, u, vocab):
            branch = F.silu(F.linear(x, w))
            x.add_(.25)
            y = F.layer_norm(x + F.linear(branch, u), (128,))
            return F.linear(y[:, 5:8], vocab)

        def observed(x, w, u, vocab):
            hidden = F.linear(x, w)
            a = F.linear(hidden[:, :3], u)
            b = F.linear(hidden[:, -3:], u)
            residual = (hidden + x).tanh()
            return a, b, F.linear(residual[:, 5:8], vocab), residual, residual[:, 2::3]

        gen = torch.Generator(device="cuda").manual_seed(258)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen) / 8

        weights = rand(128, 128), rand(128, 128), rand(94, 128)
        for fn in (head, observed):
            fast = autocompile.compile(fn, strict=True, dynamic=False)
            for batch in (1, 4):
                x = rand(batch, 19, 128)
                ref = x.clone()
                actual = fast(x, *weights)
                torch.testing.assert_close(actual, fn(ref, *weights), rtol=1e-4, atol=2e-5, check_stride=True)
                torch.testing.assert_close(x, ref)
                if fn is observed:
                    actual[-1].zero_()
                    self.assertEqual(actual[-2][:, 2::3].count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_decode_attention_asymmetric_mask_and_stream(self):
        def attend(q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.19, enable_gqa=True)

        fast = autocompile.compile(attend, strict=True)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            gen = torch.Generator(device="cuda").manual_seed(22)
            q = torch.randn(2, 4, 1, 192, device="cuda", generator=gen)
            k = torch.randn(2, 2, 65, 192, device="cuda", generator=gen)
            v = torch.randn(2, 2, 65, 128, device="cuda", generator=gen)
            mask = torch.zeros(2, 1, 1, 65, device="cuda")
            mask[0] = -torch.inf
            mask[1, :, :, 0::2] = -1.5
            expected = attend(q, k, v, mask)
            actual = fast(q, k, v, mask)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
            self.assertEqual(actual[0].abs().max().item(), 0.0)

    @torch.inference_mode()
    def test_sinks_count_once_across_waves_and_empty_windows(self):
        def attend(q, k, v, mask, bias):
            scores = ((q @ k.transpose(-1, -2)) * 0.0625).masked_fill(~mask, -torch.inf)
            sinks = bias.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
            probs = torch.cat((scores, sinks), -1).softmax(-1)
            return probs[..., :-1] @ v

        reports = []
        compiled = autocompile.compile(attend, strict=True, report=reports.append)
        gen = torch.Generator(device="cuda").manual_seed(582)
        k = torch.randn(2, 3, 129, 192, device="cuda", generator=gen)
        v = torch.randn(2, 3, 129, 128, device="cuda", generator=gen)
        bias = torch.tensor([-1., 3., 8.], device="cuda")
        for length in (1, 5):
            q = torch.randn(2, 3, length, 192, device="cuda", generator=gen)
            mask = torch.rand(2, 1, length, 129, device="cuda", generator=gen) > .3
            mask[0, 0, 0] = False
            expected = attend(q, k, v, mask, bias)
            torch.testing.assert_close(compiled(q, k, v, mask, bias), expected, atol=3e-6, rtol=1e-4)
        self.assertTrue(all("attention+sink" in r.kernels for r in reports))

    @torch.inference_mode()
    def test_growing_cache_initial_empty_tensor(self):
        def append(x):
            empty = torch.tensor([], dtype=x.dtype, device=x.device)
            return torch.cat([empty, x], dim=-2)

        x = torch.arange(96, device="cuda").reshape(2, 4, 12).transpose(0, 1)
        out = autocompile.compile(append, strict=True)(x)
        torch.testing.assert_close(out, append(x), check_stride=True)
        out.zero_()
        self.assertEqual(x.max().item(), 95)

    @torch.inference_mode()
    def test_rectangular_bfloat16_cache_mask(self):
        def attend(q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        gen = torch.Generator(device="cuda").manual_seed(31)
        q = torch.randn(1, 7, 4, 32, device="cuda", dtype=torch.bfloat16, generator=gen).transpose(1, 2)
        k, v = [torch.randn(1, 4, 24, 32, device="cuda", dtype=q.dtype, generator=gen) for _ in range(2)]
        mask = torch.ones(1, 1, 7, 24, device="cuda", dtype=torch.bool).tril()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            expected = attend(q, k, v, mask)
        actual = autocompile.compile(attend, strict=True)(q, k, v, mask)
        torch.testing.assert_close(actual, expected, atol=.01, rtol=.01)
        torch.testing.assert_close(actual[:, :, 0], v[:, :, 0], atol=0, rtol=0)

    @torch.inference_mode()
    def test_growing_cache_reuses_symbolic_decode(self):
        def step(q, old, row):
            cache = torch.cat((old, row), dim=2)
            positions = torch.arange(cache.shape[2], device=q.device)
            mask = positions >= old.shape[2] - 15
            y = F.scaled_dot_product_attention(q, cache, cache, attn_mask=mask[None, :])
            return y, cache, cache[:, :, -2:]

        reports = []
        compiled = autocompile.compile(step, strict=True, report=reports.append)
        gen = torch.Generator(device="cuda").manual_seed(93)
        q = torch.randn(1, 2, 1, 32, device="cuda", generator=gen)
        state = torch.randn(1, 2, 19, 32, device="cuda", generator=gen)
        for _ in range(17):
            row = torch.randn(q.shape, device=q.device, generator=gen)
            expected = step(q, state, row)
            result = compiled(q, state, row)
            torch.testing.assert_close(result, expected, check_stride=True, atol=2e-5, rtol=1e-4)
            state = result[1]
            self.assertEqual(result[2].data_ptr(), state[:, :, -2:].data_ptr())
        self.assertLessEqual(len(reports), 3)

    @torch.inference_mode()
    def test_noncontiguous_batched_matmul_and_causal_attention(self):
        def f(q, k, v):
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            scores = q @ k.transpose(-1, -2)
            return attn, scores.softmax(-1) @ v

        gen = torch.Generator(device="cuda").manual_seed(97)
        q, k, v = [torch.randn(2, 7, 3, 13, generator=gen, device="cuda").transpose(1, 2) for _ in range(3)]
        torch.testing.assert_close(autocompile.compile(f, strict=True)(q, k, v), f(q, k, v), atol=1e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_packed_sequences_across_wave_boundary(self):
        def packed(x, pos, weight):
            segments = (torch.diff(pos, prepend=pos[:, :1] - 1, dim=-1) != 1).cumsum(-1)
            rows = torch.arange(pos.shape[0], device=pos.device)[:, None, None]
            cols = torch.arange(pos.shape[1], device=pos.device)
            mask = segments[rows, cols[:, None]] == segments[rows, cols]
            a = x.float()
            a = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6)
            q = (weight * a.to(x.dtype)).transpose(1, 2)
            kv = q[:, :2, None].expand(-1, -1, 2, -1, -1).reshape_as(q)
            return F.scaled_dot_product_attention(q, kv, kv.clone(), attn_mask=mask[:, None]), F.pad(mask, (2, 4))

        pos = torch.arange(73, device="cuda").expand(2, -1).clone()
        pos[0, 64:] -= 64
        pos[1, 15:] -= 15
        gen = torch.Generator(device="cuda").manual_seed(49)
        x = torch.randn(2, 73, 4, 32, device="cuda", generator=gen, dtype=torch.bfloat16)
        weight = torch.randn(32, device="cuda", generator=gen, dtype=x.dtype)
        expected = packed(x, pos, weight)
        actual = autocompile.compile(packed, strict=True)(x, pos, weight)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    @torch.inference_mode()
    def test_large_row_reductions_and_ties(self):
        def f(x, residual):
            y = x + residual
            z = F.layer_norm(y, (513,))
            values, indices = z.topk(8)
            return y, z, z.softmax(-1), values, indices, z.argmax(-1)

        x = torch.linspace(-10, 10, 1539, device="cuda").view(3, 513)
        residual = x.cos()
        residual[1] = -x[1]
        actual = autocompile.compile(f, strict=True)(x, residual)
        expected = f(x, residual)
        torch.testing.assert_close(actual[:4], expected[:4], atol=3e-5, rtol=1e-4)
        torch.testing.assert_close(actual[-1], expected[-1])
        torch.testing.assert_close(actual[1].gather(-1, actual[4]), actual[3])
        self.assertEqual(actual[4][1].unique().numel(), 8)

    @torch.inference_mode()
    def test_vocabulary_argmax_tails_and_cross_block_ties(self):
        def sample(x):
            return x.argmax(-1, keepdim=True), x.topk(1).values

        x = torch.full((5, 152577), -torch.inf, device="cuda", dtype=torch.bfloat16)
        x[0, -1] = 1
        x[1, [136007, 4097]] = 2
        x[2, 1538], x[2, 9251] = -0., 0.
        x[3, [117779, 75133]] = torch.nan
        run = autocompile.compile(sample, strict=True, dynamic=False)
        for _ in range(2):
            index, value = run(x)
            torch.testing.assert_close(index, x.argmax(-1, keepdim=True))
            torch.testing.assert_close(value, x.gather(-1, index), rtol=0, atol=0, equal_nan=True)
            x.copy_(x.flip(-1))

    @torch.no_grad()
    def test_unhandled_graph_compiles_without_partial_cache_writes(self):
        def f(x, counter):
            counter.add_(1)
            return torch.linalg.vector_norm(x + counter)

        reports = []
        compiled = autocompile.compile(f, report=reports.append)
        x = torch.arange(7, dtype=torch.float32, device="cuda")
        counter = torch.zeros((), device="cuda")
        torch.testing.assert_close(compiled(x, counter), torch.linalg.vector_norm(x + 1))
        self.assertEqual(counter.item(), 1)
        self.assertEqual(reports[0].backend, "inductor")
        self.assertIn("vector_norm", reports[0].reason)
