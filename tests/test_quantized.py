import unittest

import torch
from torch.nn import functional as F

import autocompile
from autocompile.quantized import _to_fnuz_, fp8_linear, mxfp4_linear, mxfp4_moe


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm required')
class PackedTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator(device='cuda').manual_seed(904)

    def rand(self, *shape):
        return torch.randn(*shape, device='cuda', generator=self.gen).bfloat16()

    def packed(self, *shape):
        return torch.randint(0, 256, shape, device='cuda', generator=self.gen, dtype=torch.uint8)

    @torch.no_grad()
    def test_fn_and_fnuz_special_values_and_exposed_dequantization(self):
        def decode(w):
            return w.float(), w.bfloat16()

        fast = autocompile.compile(decode, strict=True, dynamic=False)
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            w = torch.arange(256, device='cuda').byte().view(dtype)
            torch.testing.assert_close(fast(w), decode(w), rtol=0, atol=0, equal_nan=True)

    @torch.no_grad()
    def test_load_time_rebase_preserves_scaled_codes(self):
        w = torch.arange(256, device='cuda').byte().view(torch.float8_e4m3fn)
        scales = torch.tensor([[.03125], [-.0047]], device='cuda')
        expected = w.float() * scales
        converted, scales = _to_fnuz_(w, scales)
        torch.testing.assert_close(converted.float() * scales, expected, atol=0, rtol=0, equal_nan=True)
        w = torch.tensor([.25], device='cuda').to(torch.float8_e4m3fn)
        scales = torch.tensor([torch.finfo(torch.float32).max], device='cuda')
        expected = w.float() * scales
        converted, scales = _to_fnuz_(w, scales)
        torch.testing.assert_close(converted.float() * scales, expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_all_fp8_codes_inside_projection(self):
        x = torch.zeros((1, 128), dtype=torch.bfloat16, device='cuda')
        x[0, 0] = 1
        scales = torch.ones((2, 1), device='cuda')
        fast = autocompile.compile(fp8_linear, strict=True, dynamic=False)
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            bits = torch.arange(256, device='cuda').byte().view(-1, 1).expand(-1, 128).contiguous()
            w = bits.view(dtype)
            torch.testing.assert_close(fast(x, w, scales), w[:, :1].T.bfloat16(), rtol=0, atol=0, equal_nan=True)

    @torch.no_grad()
    def test_fp8_partial_blocks_live_scales_and_gate(self):
        def layer(x, w, s, u, us, row_scale):
            y = fp8_linear(x, w, s)
            z = fp8_linear(x, u, us)
            # Per-row blocks reconstruct interleaved shards without requantizing.
            return F.silu(y) * z, fp8_linear(x, w, row_scale, 1, 128)

        reports = []
        fast = autocompile.compile(layer, strict=True, dynamic=False, report=reports.append)
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            x = self.rand(5, 256)
            w = self.rand(139 * 256 + 1).to(dtype)[1:].view(139, 256)
            u = self.rand(139, 256).to(dtype)
            s = self.rand(2, 2).float().abs() / 32
            us = self.rand(2, 2).float().abs() / 32
            rows = self.rand(139, 2).float() / 32
            for _ in range(2):
                args = (x, w, s, u, us, rows)
                torch.testing.assert_close(fast(*args), layer(*args), atol=.004, rtol=.02)
                s.neg_()
                rows.mul_(.5)
            self.assertIn('fp8+swiglu', reports[-1].kernels)
            self.assertIn('fp8', reports[-1].kernels)

    @torch.no_grad()
    def test_prefill_reads_current_weights_and_partial_scale_blocks(self):
        fast = autocompile.compile(fp8_linear, strict=True, dynamic=False)
        x = self.rand(129, 512)
        for dtype, block in ((torch.float8_e4m3fnuz, 1), (torch.float8_e4m3fn, 128)):
            packed = self.rand(529 * 512 + 1).to(dtype)[1:].view(529, 512)
            scale = self.rand((529 + block - 1) // block, 4).float() / 32
            for _ in range(2):
                args = x, packed, scale, block
                torch.testing.assert_close(fast(*args), fp8_linear(*args), atol=.004, rtol=.02)
                scale.neg_()
                packed[1:].copy_(packed[:-1].clone())

    @torch.no_grad()
    def test_partial_rotary_cache_writes_and_dynamic_positions(self):
        def rotate(t, c, s):
            r = t[..., :32]
            a, b = r.chunk(2, -1)
            return torch.cat((r * c + torch.cat((-b, a), -1) * s, t[..., 32:]), -1)

        def step(x, w, scales, pos, cos, sin, keys, values):
            q, k, v = fp8_linear(x, w, scales).split((256, 128, 64), -1)
            q = rotate(q.view(-1, 4, 64), cos, sin)
            k = rotate(k.view(-1, 2, 64), cos, sin)
            keys.index_copy_(0, pos, k)
            values.index_copy_(0, pos, v.view(-1, 2, 32) * .707)
            return q, keys, values

        reports = []
        fast = autocompile.compile(step, strict=True, dynamic=False, report=reports.append)
        w = self.rand(448, 512).to(torch.float8_e4m3fn)
        scales = self.rand(4, 4).float().abs() / 32
        for rows in (1, 5, 17, 32):
            keys, values = self.rand(3 * rows, 2, 64), self.rand(3 * rows, 2, 32)
            ref = (keys.clone(), values.clone())
            for start in (2, 0):
                pos = torch.arange(start, start + 3 * rows, 3, device='cuda').flip(0)
                args = (self.rand(rows, 512), w, scales, pos, self.rand(rows, 1, 32), self.rand(rows, 1, 32))
                versions = keys._version, values._version
                y = fast(*args, keys, values)
                self.assertEqual((keys._version, values._version), tuple(n + 1 for n in versions))
                torch.testing.assert_close(y, step(*args, *ref), atol=.01, rtol=.025)
                self.assertIn('fp8+rope+kv', reports[-1].kernels)

    @torch.no_grad()
    def test_nibbles_scale_endpoints_and_duplicate_routes(self):
        def apply(x, w, s, ids):
            return mxfp4_linear(x, w, s, ids)

        # One hot activations distinguish even/odd nibbles and group boundaries.
        x = torch.eye(64, device='cuda', dtype=torch.bfloat16)
        w = torch.arange(32, dtype=torch.uint8, device='cuda').repeat(3, 3, 1)
        w[0].fill_(0xF1)
        w[1].fill_(0xB6)
        s = torch.tensor([[[127, 128], [0, 126], [255, 127]]], dtype=torch.uint8, device='cuda').repeat(3, 1, 1)
        ids = torch.tensor([0, 1, 0], device='cuda').repeat(64, 1)
        expected = apply(x, w, s, ids)
        self.assertEqual(expected[0, 0, 0].item(), .5)
        self.assertEqual(expected[33, 0, 0].item(), -12.)
        self.assertEqual(expected[1, 1, 0].item(), -1.5)
        fast = autocompile.compile(apply, strict=True, dynamic=False)
        torch.testing.assert_close(fast(x, w, s, ids), expected, atol=0, rtol=0, equal_nan=True)

    @torch.no_grad()
    def test_wide_experts_offset_packets_signed_zero_and_live_routes(self):
        # Odd row counts cross wave and block boundaries. Misalign the
        # tensors without changing the dense strides seen by Dynamo.
        x = self.rand(2 * 2048 + 1)[1:].view(2, 2048)
        w = self.packed(5 * 19 * 1024 + 1)[1:].view(5, 19, 1024)
        w[3].fill_(0x88)
        s = self.packed(5, 19, 64) % 4 + 120
        ids = torch.tensor([[3, 0], [2, 1]], device='cuda')

        def project(x, w, s, ids):
            return mxfp4_linear(x, w, s, ids)

        run = autocompile.compile(project, strict=True, dynamic=False)
        for _ in range(2):
            torch.testing.assert_close(run(x, w, s, ids), mxfp4_linear(x, w, s, ids), atol=.008, rtol=.02)
            ids.add_(1)

    @torch.no_grad()
    def test_corrected_routes_cross_layer_residual_and_graph_replay(self):
        def block(x, router, bias, gu, gs, down, ds, residual, gamma):
            branch = mxfp4_moe(x, router, bias, gu, gs, down, ds, 3)
            skip = residual + branch
            f = skip.float()
            return gamma * (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)).bfloat16(), skip

        plans = []
        run = autocompile.compile(block, strict=True, dynamic=False, report=plans.append)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            bias = torch.arange(7, device='cuda', dtype=torch.float32) * .18
            x, router = self.rand(3, 64), self.rand(7, 64) / 16
            gu, down = self.packed(7, 192, 32), self.packed(7, 64, 48)
            gs, ds = self.packed(7, 192, 2) % 3 + 121, self.packed(7, 64, 3) % 3 + 121
            args = (x, router, bias, gu, gs, down, ds, self.rand(3, 64), self.rand(64))
            torch.testing.assert_close(run(*args), block(*args), rtol=.02, atol=.012)
            self.assertIn('mxfp4+moe+residual+rmsnorm', plans[-1].kernels)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = run(*args)
            for _ in range(2):
                x.neg_()
                bias.neg_()
                gs.add_(1)
                graph.replay()
                torch.testing.assert_close(captured, block(*args), rtol=.02, atol=.012)

    @torch.inference_mode()
    def test_grouped_experts_rebuild_partial_tiles_on_replay(self):
        # First force every request to the same set, then disperse those
        # routes across two waves of experts without recapturing the graph.
        h, width, e, top = 1024, 512, 69, 3
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            router = self.rand(e, h) / 32
            bias = torch.zeros(e, device='cuda')
            gu = self.packed(e, 2*width, h//2)
            gs = self.packed(e, 2*width, h//32) % 3 + 118
            down = self.packed(e, h, width//2)
            ds = self.packed(e, h, width//32) % 3 + 118
            run = autocompile.compile(mxfp4_moe, strict=True, dynamic=False)
            for rows in (2, 19, 71):
                x = self.rand(rows, h)
                bias.zero_()
                bias[[1, 64, 68]] = 2.
                args = x, router, bias, gu, gs, down, ds, top
                run(*args)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    got = run(*args)
                for _ in range(2):
                    g.replay()
                    torch.testing.assert_close(got, mxfp4_moe(*args), rtol=.025, atol=.004)
                    x.neg_()
                    bias.zero_()
                    gs.copy_(gs.roll(1, 0))

    @torch.no_grad()
    def test_down_mix_cross_wave_routes_and_partial_packets(self):
        # Eight selected experts spread over the workgroup. The correction
        # deliberately pulls winners from both ends of several DPP rows.
        top = 8
        h, width, experts = 96, 160, 257
        x = self.rand(3, h)
        router = self.rand(experts, h) / 16
        bias = torch.zeros(experts, device='cuda')
        bias[[0, 4, 78, 95, 131, 158, 249, 256]] = 2.
        args = (x, router, bias, self.packed(experts, 2*width, h//2), self.packed(experts, 2*width, h//32) % 3 + 121,
                self.packed(experts, h, width//2), self.packed(experts, h, width//32) % 3 + 121, top)
        run = autocompile.compile(mxfp4_moe, strict=True, dynamic=False, autotune=False)
        for _ in range(2):
            torch.testing.assert_close(run(*args), mxfp4_moe(*args), rtol=.02, atol=.008)
            bias.copy_(bias.roll(37))

    @torch.no_grad()
    def test_exposed_topk_and_gate_keep_unfused_semantics(self):
        def exposed(x, router, bias, gu, gs, down, ds):
            scores = F.linear(x.float(), router.float()).sigmoid()
            ranks, ids = (scores + bias).topk(2)
            p = scores.gather(-1, ids)
            p = p / (p.sum(-1, keepdim=True) + 1e-20)
            g, u = mxfp4_linear(x, gu, gs, ids).chunk(2, -1)
            z = mxfp4_linear(F.silu(g) * u, down, ds, ids)
            return (z.float() * p.unsqueeze(-1)).sum(1).bfloat16(), g, ranks

        args = (self.rand(2, 64), self.rand(5, 64) / 8, self.rand(5).float(), self.packed(5, 64, 32),
                self.packed(5, 64, 2) % 3 + 121, self.packed(5, 64, 16), self.packed(5, 64, 1) % 3 + 121)
        fast = autocompile.compile(exposed, strict=True, dynamic=False)
        torch.testing.assert_close(fast(*args), exposed(*args), atol=.008, rtol=.015)
