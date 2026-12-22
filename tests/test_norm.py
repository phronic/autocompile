import unittest

import torch
from torch.nn import functional as F

import autocompile


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm required")
class NormTest(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_and_full_rotary_with_offset_tables(self):
        def rotate(x, weight, cos, sin):
            x = F.rms_norm(x, (x.shape[-1],), weight, eps=1e-6)
            width = cos.shape[-1]
            prefix = x[..., :width]
            a, b = prefix.chunk(2, -1)
            y = prefix * cos + torch.cat((-b, a), -1) * sin
            if width == x.shape[-1]:
                return y
            return torch.cat((y, x[..., width:]), -1)

        gen = torch.Generator(device="cuda").manual_seed(193)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen).half()

        for width, rotary in ((128, 64), (128, 128), (192, 128), (256, 256)):
            x = rand(2, 5, 3, width)
            weight = rand(width)
            phase = rand(2, 7, 1, 2 * rotary)
            args = (x, weight, phase.cos()[:, 2:, :, 1::2], phase.sin()[:, 2:, :, 1::2])
            reports = []
            actual = autocompile.compile(rotate, strict=True, dynamic=False, report=reports.append)(*args)
            torch.testing.assert_close(actual, rotate(*args), atol=0.002, rtol=0.003)
            self.assertIn("rmsnorm+rope", reports[-1].kernels)

    @torch.inference_mode()
    def test_rotary_after_token_head_transpose(self):
        def rotate(x, weight, cos, sin):
            h = F.rms_norm(x, (128,), weight, eps=1e-6).transpose(1, 2)
            a, b = h.chunk(2, -1)
            return h * cos + torch.cat((-b, a), -1) * sin

        gen = torch.Generator(device="cuda").manual_seed(106)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float16)

        reports = []
        fast = autocompile.compile(rotate, strict=True, dynamic=False, report=reports.append)
        for length in (1, 3):
            phase = rand(2, 1, length, 128)
            args = rand(2, length, 4, 128), rand(128), phase.cos(), phase.sin()
            torch.testing.assert_close(fast(*args), rotate(*args), atol=.003, rtol=.003)
            if length == 1:
                self.assertIn("rmsnorm+rope", reports[-1].kernels)

    @torch.no_grad()
    def test_batched_rotary_append_replays_distinct_kv_rows(self):
        def update(q, k, v, gamma, cos, sin, cursor, keys, values):
            def rotate(x):
                z = F.rms_norm(x, (128,), gamma, eps=1e-6)
                a, b = z.chunk(2, -1)
                return z * cos + torch.cat((-b, a), -1) * sin

            query, key = rotate(q), rotate(k)
            pos = torch.arange(1, device=q.device) + cursor
            cursor.add_(1)
            keys.index_copy_(2, pos, key)
            values.index_copy_(2, pos, v)
            return query

        gen = torch.Generator(device='cuda').manual_seed(627)

        def rand(*shape):
            return torch.randn(*shape, generator=gen, device='cuda', dtype=torch.float16)

        q, k, v = rand(3, 6, 1, 128), rand(3, 2, 1, 128), rand(3, 2, 1, 128)
        phase = rand(3, 1, 1, 128)
        args = q, k, v, rand(128), phase.cos(), phase.sin()
        state = torch.zeros((), device='cuda', dtype=torch.long), rand(3, 2, 3, 128), rand(3, 2, 3, 128)
        expected = tuple(t.clone() for t in state)
        fast = autocompile.compile(update, strict=True, dynamic=False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fast(*args, *state)
            update(*args, *expected)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                actual = fast(*args, *state)
            for _ in range(2):
                k.neg_()
                v.add_(.5)
                ref = update(*args, *expected)
                g.replay()
                torch.testing.assert_close((actual, state), (ref, expected), atol=.003, rtol=.003)

    @torch.no_grad()
    def test_prefill_rotary_replays_strided_heads_and_offset_cache(self):
        def append(q, k, v, cos, sin, cursor, keys, values):
            def rotate(x):
                left, right = x.chunk(2, -1)
                return x * cos + torch.cat((-right, left), -1) * sin

            query, key = rotate(q), rotate(k)
            positions = torch.arange(q.size(2), device=q.device) + cursor
            cursor.add_(q.size(2))
            keys.index_copy_(2, positions, key)
            values.index_copy_(2, positions, v)
            return query

        gen = torch.Generator(device='cuda').manual_seed(733)
        for dtype, d in ((torch.bfloat16, 128), (torch.float16, 64)):
            def rand(*shape):
                return torch.randn(*shape, generator=gen, device='cuda', dtype=dtype)

            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                q = rand(2, 35, 5, d).transpose(1, 2)
                k, v = (rand(2, 35, 2, d + 1)[..., 1:].transpose(1, 2) for _ in range(2))
                cos, sin = (rand(2, 1, 35, d + 1)[..., 1:] for _ in range(2))
                caches = [rand(2*2*109*d + 1)[1:].view(2, 2, 109, d) for _ in range(2)]
                state = (torch.ones((), device='cuda', dtype=torch.long), *caches)
                ref = tuple(t.clone() for t in state)
                args = q, k, v, cos, sin
                fast = autocompile.compile(append, strict=True, dynamic=False)
                fast(*args, *state)
                append(*args, *ref)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = fast(*args, *state)
                for _ in range(2):
                    k.neg_()
                    sin.neg_()
                    v.mul_(.5)
                    expected = append(*args, *ref)
                    graph.replay()
                    torch.testing.assert_close((output, state), (expected, ref), rtol=0, atol=0)

    @torch.inference_mode()
    def test_packed_qkv_prefill_and_decode_write_only_selected_rows(self):
        def append(x, wq, wk, wv, cos, sin, pos, keys, values):
            def heads(w):
                return F.linear(x, w).view(x.size(0), x.size(1), -1, 64).transpose(1, 2)

            def rotate(t):
                a, b = t.chunk(2, -1)
                return t * cos + torch.cat((-b, a), -1) * sin

            q, k, v = heads(wq), heads(wk), heads(wv)
            q, k = rotate(q), rotate(k)
            keys.index_copy_(2, pos, k)
            values.index_copy_(2, pos, v)
            return q

        gen = torch.Generator(device='cuda').manual_seed(475)

        def rand(*shape):
            return torch.randn(*shape, device='cuda', generator=gen, dtype=torch.bfloat16)

        weights = tuple(torch.nn.Parameter(rand(n, 256) / 16) for n in (512, 128, 128))
        fast = autocompile.compile(append, strict=True, dynamic=False, pack_weights=True)
        keys, values = rand(32, 2, 6, 64), rand(32, 2, 6, 64)
        ref = keys.clone(), values.clone()
        for rows in ([3, 1, 4], [2]):
            phase = rand(1, 1, len(rows), 64)
            args = rand(32, len(rows), 256), *weights, phase.cos(), phase.sin(), torch.tensor(rows, device='cuda')
            actual = fast(*args, keys, values)
            expected = append(*args, *ref)
            torch.testing.assert_close((actual, keys, values), (expected, *ref), atol=.016, rtol=.02)

    @torch.inference_mode()
    def test_join_keeps_branch_storage_and_row_offsets(self):
        def joined(x, y, wx, wy):
            xf = x.float()
            inv = (xf.square().mean(-1, keepdim=True) + 0.25).rsqrt()
            a = (xf * inv).to(x.dtype) * wx
            b = F.rms_norm(y, (y.shape[-1],), wy, eps=0.003)
            return torch.cat((b, a), dim=-1), a[:, 1::2]

        def ramp(n, lo, hi):
            return torch.linspace(lo, hi, n, device="cuda").half()

        # Odd branch width makes consecutive cat row starts differently aligned.
        x = ramp(3 * 1024 + 1, -0.8, 0.7)[1:].view(3, 1024)
        y = ramp(3 * 13, -0.2, 0.5).view(3, 13)
        y[1, 4] = float("nan")
        wx, wy = ramp(1024, 0.2, 1.5), ramp(13, -1.3, -0.4)
        expected, expected_view = joined(x, y, wx, wy)
        reports = []
        actual, view = autocompile.compile(joined, strict=True, report=reports.append)(x, y, wx, wy)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3, equal_nan=True)
        torch.testing.assert_close(view, expected_view, atol=2e-3, rtol=2e-3, check_stride=True)
        self.assertIn("rmsnorm+cat", reports[0].kernels)
        before = actual.clone()
        view.zero_()
        torch.testing.assert_close(actual, before, atol=0, rtol=0, equal_nan=True)

    @torch.inference_mode()
    def test_residual_sum_rounds_before_wide_norm(self):
        def norm(x, residual, w):
            summed = x + residual
            return summed, F.rms_norm(summed, (w.shape[0],), w, eps=0.125)

        for dtype, width in ((torch.float16, 2048), (torch.bfloat16, 4096)):
            compiled = autocompile.compile(norm, strict=True)
            base = torch.linspace(-0.7, 0.9, 2 * width + 1, device="cuda").to(dtype)
            residual = torch.linspace(0.02, 0.15, 2 * width, device="cuda").to(dtype).view(2, width)
            weight = torch.linspace(-0.8, 0.6, width, device="cuda").to(dtype)
            for offset in (0, 1):
                x = base.narrow(0, offset, 2 * width).view_as(residual)
                got_sum, got_norm = compiled(x, residual, weight)
                want_sum, want_norm = norm(x, residual, weight)
                torch.testing.assert_close(got_sum, want_sum, atol=0, rtol=0)
                tol = 2 * torch.finfo(dtype).eps
                torch.testing.assert_close(got_norm, want_norm, atol=tol, rtol=tol)
