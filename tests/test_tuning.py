import unittest

import torch
from torch.nn import functional as F

import autocompile


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator(device='cuda').manual_seed(810)
        self.gfx942 = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx942'

    def rand(self, *shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device='cuda', dtype=dtype, generator=self.gen) * 0.0625

    @torch.no_grad()
    def test_dynamic_rows_ragged_heads_and_live_alignment(self):
        def step(x, w, b, u, counter):
            counter.add_(1)
            q = F.linear(x, w, b)
            first = q * 2.0
            k = F.linear(x, u)
            return first, k

        reports = []
        fast = autocompile.compile(step, strict=True, dynamic=True, report=reports.append)
        counter = torch.zeros((), device='cuda', dtype=torch.long)
        w, b, u = self.rand(131, 1032), self.rand(131), self.rand(35, 1032)
        sizes = (3, 1, 2, 5, 8, 10, 17, 64, 65, 3)
        for i, rows in enumerate(sizes):
            # Same strides but a different actual alignment on the last call.
            x = self.rand(rows * 1032 + 1)[int(i == len(sizes) - 1):][:rows * 1032].view(rows, 1032)
            actual = fast(x, w, b, u, counter)
            self.assertEqual(counter.item(), i + 1)
            expected = step(x, w, b, u, counter.clone())
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.015)
            w.neg_()
        if self.gfx942:
            self.assertTrue(any(plan.schedules for plan in reports))

    @torch.inference_mode()
    def test_shared_weights_across_row_tiles_and_ragged_tails(self):
        def project(x, w, bias, residual):
            return F.linear(x, w, bias) + residual

        fast = autocompile.compile(project, strict=True, dynamic=False, autotune=False)
        for k, n in ((512, 4103), (520, 4096)):
            w, bias = self.rand(n, k), self.rand(n)
            for m in (17, 32, 49):
                x, residual = self.rand(m, k), self.rand(m, n)
                actual = fast(x, w, bias, residual)
                torch.testing.assert_close(actual, project(x, w, bias, residual), atol=.003, rtol=.02)

    @torch.inference_mode()
    def test_prompt_projections_replay_on_a_different_stream(self):
        def layer(x, w, u):
            return F.silu(F.linear(x, w)) * F.linear(x, u) + x[..., :137]

        for dtype in (torch.bfloat16, torch.float16):
            fast = autocompile.compile(layer, strict=True, dynamic=False)
            x = self.rand(1, 97, 256, dtype=dtype)
            w = self.rand(137, 256, dtype=dtype)
            u = self.rand(137 * 256 + 1, dtype=dtype)[1:].view_as(w)
            fast(x, w, u)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = fast(x, w, u)
                for _ in range(2):
                    w.neg_()
                    x[:, -1].add_(.5)
                    graph.replay()
                    torch.testing.assert_close(actual, layer(x, w, u), atol=.001, rtol=.015)

    @torch.inference_mode()
    def test_prompt_gemm_cold_capture_and_live_alignment(self):
        def layer(x, w, u, residual, counter):
            counter.add_(1)
            return F.silu(F.linear(x, w)) * F.linear(x, u) + residual

        for dtype, tune in ((torch.bfloat16, True), (torch.float16, False)):
            def rand(*shape):
                return self.rand(*shape, dtype=dtype)

            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                x = rand(2, 65, 512)
                odd = rand(x.numel() + 1)[1:].view_as(x)
                w, u = rand(512, 512), rand(512, 512)
                residual = rand(x.numel() + 1)[1:].view_as(x)
                counter = torch.zeros((), device='cuda', dtype=torch.long)
                fast = autocompile.compile(layer, strict=True, dynamic=False, autotune=tune)

                def check(actual, inputs):
                    ref = layer(inputs, w, u, residual, counter.clone())
                    torch.testing.assert_close(actual, ref, rtol=.015, atol=.001)

                # Compile on an unaligned view. The first aligned invocation
                # is captured, so cannot initialize or time a new BLAS plan.
                check(fast(odd, w, u, residual, counter), odd)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = fast(x, w, u, residual, counter)
                graph.replay()
                check(y, x)
                check(fast(x, w, u, residual, counter), x)
                check(fast(odd, w, u, residual, counter), odd)
                self.assertEqual(counter.item(), 4)
            other = torch.cuda.Stream()
            other.wait_stream(stream)
            with torch.cuda.stream(other):
                warm = torch.cuda.CUDAGraph()
                with torch.cuda.graph(warm, stream=other):
                    z = fast(x, w, u, residual, counter)
                for _ in range(2):
                    w.neg_()
                    x[:, -1].add_(.125)
                    warm.replay()
                    check(z, x)
                self.assertEqual(counter.item(), 6)

    @torch.no_grad()
    def test_fixed_parameters_pitched_gate_replay_and_mutation_guard(self):
        if not self.gfx942:
            self.skipTest('gfx942 required')

        def gated(x, w, u, counter):
            counter.add_(1)
            return F.silu(F.linear(x, w)) * F.linear(x, u)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            plans = []
            fast = autocompile.compile(gated, strict=True, dynamic=False, pack_weights=True, report=plans.append)
            counter = torch.zeros((), dtype=torch.long, device='cuda')
            # At the same batch, a narrow gate can keep its one-launch
            # epilogue while a wide pair uses the packed, pitched result.
            for rows, k, n in ((32, 256, 1024), (32, 2048, 4096), (67, 256, 1024)):
                w, u = (torch.nn.Parameter(self.rand(n, k)) for _ in range(2))
                x = self.rand(rows, k)
                odd = self.rand(x.numel() + 1)[1:].view_as(x)
                for src in (x, odd):
                    actual = fast(src, w, u, counter)
                    ref = gated(src, w, u, counter.clone())
                    torch.testing.assert_close(actual, ref, atol=.001, rtol=.02)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = fast(x, w, u, counter)
                x.neg_()
                graph.replay()
                torch.testing.assert_close(actual, gated(x, w, u, counter.clone()), atol=.001, rtol=.02)
                if rows == 67 or k == 2048:
                    self.assertEqual(plans[-1].packed_bytes, w.nbytes + u.nbytes)
                    w.neg_()
                    with self.assertRaisesRegex(RuntimeError, 'fixed parameters'):
                        fast(x, w, u, counter)
            self.assertEqual(counter.item(), 9)

    @torch.inference_mode()
    def test_packing_does_not_swallow_returned_views_or_mutable_weights(self):
        def update(x, w, u):
            a = F.linear(x, w)
            b = F.linear(x, u)
            u.add_(w)
            return a + b, a, a[:, 5::3], F.linear(x, u)

        x = self.rand(65, 256)
        w, u = (torch.nn.Parameter(self.rand(384, 256)) for _ in range(2))
        ref_u = u.clone()
        fast = autocompile.compile(update, strict=True, dynamic=False, pack_weights=True, autotune=False)
        for _ in range(2):
            actual = fast(x, w, u)
            torch.testing.assert_close(actual, update(x, w, ref_u), check_stride=True, atol=.001, rtol=.02)
            torch.testing.assert_close(u, ref_u)
            actual[2].zero_()
            self.assertEqual(actual[1][:, 5::3].count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_paired_rows_own_bias_and_residual_offsets(self):
        def project(x, w, b, residual):
            return F.linear(x, w, b) + residual

        fast = autocompile.compile(project, strict=True, dynamic=False, autotune=False)
        args = [self.rand(*size, dtype=torch.float16)
                for size in ((2, 2048), (133, 2048), (133,), (2, 133))]
        for _ in range(2):
            torch.testing.assert_close(fast(*args), project(*args), atol=0.001, rtol=0.005)
            args[0][1].neg_()
            args[3][0].mul_(2.)

    @torch.inference_mode()
    def test_capture_before_tuning_then_replay_with_changed_weights(self):
        def step(x, w, b, r, counter):
            gu = F.linear(x, w, b)
            a, u = gu.chunk(2, -1)
            counter.add_(1)
            return F.silu(a) * u + r

        reports = []
        fast = autocompile.compile(step, strict=True, dynamic=False, report=reports.append)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            w, b, r = self.rand(262, 264), self.rand(262), self.rand(5, 131)
            x = self.rand(5, 264)
            counter = torch.zeros((), device='cuda', dtype=torch.long)
            # Compile using the unaligned fallback. First aligned call is
            # captured: synchronizing or creating timing events would fail.
            odd = self.rand(x.numel() + 1)[1:].view_as(x)
            torch.testing.assert_close(fast(odd, w, b, r, counter), step(odd, w, b, r, counter.clone()),
                                       atol=0.0015, rtol=0.015)
            self.assertFalse(reports[-1].schedules)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = fast(x, w, b, r, counter)
            self.assertFalse(reports[-1].schedules)
            for i in range(2):
                x.neg_()
                w[:131].add_(0.05)
                g.replay()
                self.assertEqual(counter.item(), 2 + i)
                torch.testing.assert_close(out, step(x, w, b, r, counter.clone()), atol=0.0015, rtol=0.015)
            expected = step(x, w, b, r, counter.clone())
            actual = fast(x, w, b, r, counter)
            self.assertEqual(counter.item(), 4)
            torch.testing.assert_close(actual, expected, atol=0.0015, rtol=0.015)
            if self.gfx942:
                self.assertTrue(reports[-1].schedules)
            tuned = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tuned, stream=stream):
                out = fast(x, w, b, r, counter)
            tuned.replay()
            self.assertEqual(counter.item(), 5)
            torch.testing.assert_close(out, actual, atol=0, rtol=0)

    @torch.inference_mode()
    def test_fp16_routed_swiglu_and_negative_repeated_ids(self):
        def experts(x, w, ids):
            rows = x.repeat_interleave(2, dim=0)
            gu = torch.bmm(w[ids], rows.unsqueeze(-1)).squeeze(-1)
            g, u = gu.chunk(2, -1)
            return F.silu(g) * u

        x = self.rand(3, 264, dtype=torch.float16)
        bank = self.rand(5, 134, 264, dtype=torch.float16)
        ids = torch.tensor([-1, 0, 3, 1, 1, -5], device='cuda')
        for tune in (False, True):
            reports = []
            fast = autocompile.compile(experts, strict=True, autotune=tune, report=reports.append)
            for _ in range(2):
                torch.testing.assert_close(fast(x, bank, ids), experts(x, bank, ids), atol=3e-5, rtol=0.01)
                ids.copy_(ids.flip(0))
            self.assertEqual(bool(reports[-1].schedules), tune and self.gfx942)

    @torch.inference_mode()
    def test_fused_position_scan_preserves_views_and_effects(self):
        def positions(x, state):
            steps = torch.arange(x.size(1), device=x.device)
            pos = x + steps
            flags = torch.diff(pos, prepend=pos[:, :1] - 1, dim=-1) != 1
            segments = flags.cumsum(-1)
            state.copy_(segments)
            return pos[:, 2::2], segments, state + steps

        fast = autocompile.compile(positions, strict=True, dynamic=False)
        x = torch.randint(5, (3, 95), device='cuda', generator=self.gen)
        state, ref = torch.zeros_like(x), torch.zeros_like(x)
        for _ in range(2):
            actual = fast(x, state)
            expected = positions(x, ref)
            torch.testing.assert_close(actual, expected, check_stride=True)
            torch.testing.assert_close(state, ref)
            actual[1].zero_()
            torch.testing.assert_close(state, ref)
            x.zero_()

    @torch.inference_mode()
    def test_no_hoisting_across_weight_producer_or_write(self):
        def projections(x, w, delta):
            a = F.linear(x, w)
            b = F.linear(x, w + delta)
            w.add_(delta)
            return a, b, F.linear(x, w)

        fast = autocompile.compile(projections, strict=True)
        x, w, delta = self.rand(4, 256), self.rand(67, 256), self.rand(67, 256)
        expected = projections(x, w.clone(), delta)
        torch.testing.assert_close(fast(x, w, delta), expected, atol=0.001, rtol=0.015)
