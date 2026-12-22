import importlib.util
import unittest

import torch
from torch.nn import functional as F

import autocompile


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available() and importlib.util.find_spec("aiter"),
                     "ROCm and AMD AITER required")
class AiterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global aiter
        import aiter

    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(741)
        self.plans = []

    def rand(self, *shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=self.gen)

    def compile(self, fn, **options):
        return autocompile.compile(fn, strict=True, report=self.plans.append, **options)

    @torch.inference_mode()
    def test_project_gate_and_fused_residual(self):
        def block(x, w, scale):
            packed = F.linear(aiter.rms_norm(x, scale, 1e-6), w)
            gate = x.new_empty(x.shape)
            aiter.silu_and_mul(gate, packed)
            y, residual = torch.empty_like(x), torch.empty_like(x)
            aiter.rmsnorm2d_fwd_with_add(y, gate, x, residual, scale, 1e-5)
            return y, residual

        fast = self.compile(block, dynamic=False)
        w, scale = self.rand(1024, 512) / 24, self.rand(512)
        for batch in (1, 8, 32):
            x = self.rand(batch, 512)
            want = block(x, w, scale)
            torch.testing.assert_close(fast(x, w, scale), want, atol=.035, rtol=.04)
            plan = self.plans[-1]
            self.assertEqual(plan.backend, "hip")
            self.assertEqual(len(plan.converted_ops), 3)
            self.assertEqual(plan.kernels, ("rmsnorm", "project+swiglufloat", "residual+rmsnorm"))
            self.assertEqual(plan.workspace_bytes, 2 * x.nbytes)

    @torch.no_grad()
    def test_caller_buffers_and_aliased_residual_survive_replay(self):
        def update(x, residual, w, dst):
            before = dst * 2
            aiter.silu_and_mul(dst, x, limit=2.3)
            aiter.fused_add_rms_norm_cu(dst, residual, w, 1e-5)
            return before, dst, residual

        fast = self.compile(update, dynamic=False)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x, residual, w, dst = self.rand(4, 2048), self.rand(4, 1024), self.rand(1024), self.rand(4, 1024)
            orig = dst._version, residual._version
            want = update(x, residual.clone(), w, dst.clone())
            actual = fast(x, residual, w, dst)
            self.assertIs(actual[1], dst)
            self.assertIs(actual[2], residual)
            self.assertGreater(dst._version, orig[0])
            self.assertGreater(residual._version, orig[1])
            torch.testing.assert_close(actual, want, atol=.02, rtol=.02)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = fast(x, residual, w, dst)
            for _ in range(2):
                x.copy_(self.rand(*x.shape) * 4)
                want = update(x, residual.clone(), w, dst.clone())
                graph.replay()
                torch.testing.assert_close(actual, want, atol=.02, rtol=.02)

    @torch.inference_mode()
    def test_residual_precision_gemma_and_t5(self):
        def add(x, r, w, sensitive):
            dst = torch.empty_like(x)
            aiter.rmsnorm2d_fwd_with_add(dst, x, r, r, w, 1e-5, True, sensitive)
            return dst, r

        fast = self.compile(add, dynamic=False)
        for width, mode in ((128, 0), (4096, 0), (512, 1)):
            x, r, w = self.rand(7, width), self.rand(7, width), self.rand(width)
            expected = add(x, r.clone(), w, mode)
            actual = fast(x, r, w, mode)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            # A changed rounding point moves a significant fraction of BF16 elements by one ULP.
            self.assertLess((actual[0] != expected[0]).float().mean().item(), .01)

    @torch.inference_mode()
    def test_wide_inplace_norm_preserves_the_fp32_sum_on_offset_views(self):
        def update(x, r, w):
            before = aiter.rms_norm(x, w, 1e-5)
            aiter.fused_add_rms_norm_cu(x, r, w, 1e-5)
            return before, x, r

        def reference(x, w):
            return (x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w.float()).bfloat16()

        fast = self.compile(update, dynamic=False)
        for width in (2048, 4096, 8192):
            for offset in (0, 1):
                x, r = (self.rand(3 * width + offset)[offset:].view(3, width) for _ in range(2))
                w = self.rand(width + offset)[offset:]
                # The two low bits of a tie use opposite rounding directions.
                x[0, :2] = 1.
                r[0, 0], r[0, 1] = 1 / 256, 3 / 256
                full = x.float() + r.float()
                expected = reference(x.float(), w), reference(full, w)
                before, out, residual = fast(x, r, w)
                self.assertIs(out, x)
                self.assertIs(residual, r)
                torch.testing.assert_close(residual, full.bfloat16(), rtol=0, atol=0)
                for got, want in zip((before, out), expected):
                    torch.testing.assert_close(got, want, atol=.001, rtol=.009)
                    self.assertLess((got != want).float().mean().item(), .001)

    @torch.inference_mode()
    def test_gated_activations_map_fusion_and_rebinding(self):
        def activate(x):
            out = torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype)
            aiter.gelu_and_mul(out, x)
            return (out + 0.25).tanh()

        fast = self.compile(activate, dynamic=True)
        for rows in (7, 37):
            x = self.rand(rows, 1024, dtype=torch.float16)
            torch.testing.assert_close(fast(x), activate(x), atol=.002, rtol=.002)
            self.assertEqual(self.plans[-1].kernels, ("map",))
            self.assertEqual(self.plans[-1].converted_ops, ("aiter::gelu_and_mul",))

    @torch.inference_mode()
    def test_activation_narrowing_and_public_out_writes(self):
        def gate(x, w, out):
            y = torch.empty_like(out)
            aiter.silu_and_mul(y, x, limit=2.3)
            aiter.rms_norm_cu(out, y, w, 1e-5)
            return y, out

        x, w, out = self.rand(16, 1024) * 4, self.rand(512), self.rand(16, 512)
        expected = gate(x, w, out.clone())
        actual = self.compile(gate)(x, w, out)
        self.assertIs(actual[1], out)
        self.assertLess((actual[0] != expected[0]).float().mean().item(), .001)
        torch.testing.assert_close(actual, expected, atol=.01, rtol=.01)

    @torch.inference_mode()
    def test_layer_norm_and_activation_variants(self):
        def run(x, w, b):
            z = aiter.layer_norm(torch.cat((x, -x), dim=-1), w, b)
            a, c = torch.empty_like(x), torch.empty_like(x)
            d, e = torch.empty_like(x), torch.empty_like(x)
            aiter.gelu_tanh_and_mul(a, z)
            aiter.swiglu_and_mul(c, z)
            aiter.gelu_fast(d, x)
            aiter.relu2(e, x)
            return a, c, d, e

        x, w, b = self.rand(8, 512), self.rand(1024), self.rand(1024)
        torch.testing.assert_close(self.compile(run)(x, w, b), run(x, w, b), rtol=.02, atol=.02)

    @torch.inference_mode()
    def test_qk_mutation_on_packed_slices(self):
        def rotate(qkv, pos, cos, sin, neox):
            q, k, v = qkv.split((512, 256, 256), dim=-1)
            aiter.rotary_embedding_fwd(pos, q, k, 128, cos, sin, neox, not neox)
            return q * 2, k + v

        fast = self.compile(rotate, dynamic=False)
        pos = torch.tensor([9, 0, 4, 15, 7], device="cuda")
        phase = self.rand(16, 32)
        for neox in (True, False):
            x = self.rand(5, 1024)
            ref = x.clone()
            args = pos, phase.cos(), phase.sin(), neox
            expected = rotate(ref, *args)
            actual = fast(x, *args)
            torch.testing.assert_close(x, ref, atol=.016, rtol=.016)
            torch.testing.assert_close(actual, expected, atol=.032, rtol=.016)
            self.assertIn("rotary_qk", self.plans[-1].kernels)

    @torch.inference_mode()
    def test_dense_flash_grouped_rectangular_prefill(self):
        def attend(q, k, v):
            return aiter.flash_attn_func(q, k, v, causal=True, softmax_scale=.082)

        q, k, v = self.rand(1, 144, 4, 128), self.rand(1, 192, 2, 128), self.rand(1, 192, 2, 128)
        from aiter.jit.utils import chip_info

        expected = attend(q, k, v)
        property_fn = chip_info.get_gfx_runtime.__wrapped__
        previous = vars(property_fn).copy()
        actual = self.compile(attend, dynamic=False)(q, k, v)
        self.assertEqual(vars(property_fn), previous)
        torch.testing.assert_close(actual, expected, atol=.009, rtol=.02, check_stride=True)
        self.assertEqual(len(self.plans[-1].kernels), 1)
        self.assertIn("attention+prefix", self.plans[-1].kernels[0])
        self.assertEqual(self.plans[-1].workspace_bytes, 0)

    @torch.inference_mode()
    def test_dense_flash_decode_and_unmasked_rows(self):
        def attend(q, k, v, causal):
            return aiter.mha_fwd(q, k, v, 0., .125, causal, -1, -1, 0, False, False)[0]

        fast = self.compile(attend, dynamic=False)
        for n, causal in ((4, True), (19, True), (4, False)):
            q, k, v = self.rand(2, n, 4, 64), self.rand(2, 79, 2, 64), self.rand(2, 79, 2, 64)
            mask = torch.ones(n, 79, dtype=torch.bool, device="cuda").tril(79 - n) if causal else None
            expected = F.scaled_dot_product_attention(
                q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2),
                mask, enable_gqa=True, scale=.125).transpose(1, 2).to(q.dtype)
            torch.testing.assert_close(fast(q, k, v, causal), expected, atol=.005, rtol=.015)
            self.assertEqual(self.plans[-1].workspace_bytes, 0)

    @torch.inference_mode()
    def test_rectangular_causal_flash_after_slot_lookup(self):
        def attend(q, keys, values, slots):
            return aiter.mha_fwd(q, keys[slots], values[slots], 0., .125, True, -1, -1, 0, False, False)[0]

        q, keys, values = self.rand(2, 3, 4, 64), self.rand(128, 2, 64), self.rand(128, 2, 64)
        slots = torch.arange(96, device="cuda").reshape(2, 48).flip(-1) - 17
        mask = torch.ones(3, 48, device="cuda", dtype=torch.bool).tril(45)
        ref = F.scaled_dot_product_attention(q.float().transpose(1, 2), keys[slots].float().transpose(1, 2),
                                             values[slots].float().transpose(1, 2), mask, enable_gqa=True)
        result = self.compile(attend, dynamic=False)(q, keys, values, slots)
        torch.testing.assert_close(result, ref.transpose(1, 2).to(q.dtype), atol=.005, rtol=.015)

    @torch.inference_mode()
    def test_observed_flash_statistics_and_uninitialized_inputs_fail_closed(self):
        def stats(q, k, v):
            return aiter.fmha_v3_fwd(q, k, v, 0., .125, False, -1, -1, True, False, 1)[:2]

        q = self.rand(1, 144, 4, 128)
        with self.assertRaisesRegex(RuntimeError, "AITER (auxiliary attention results|attention options)"):
            self.compile(stats)(q, q, q)

        def read_before_write(x):
            y = torch.empty_like(x)
            return aiter.rms_norm(y, x[0], 1e-5)

        with self.assertRaisesRegex(RuntimeError, "uninitialized"):
            self.compile(read_before_write)(self.rand(2, 512))
