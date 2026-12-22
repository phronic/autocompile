import unittest

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import autocompile


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm required")
class DecodeAttentionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_paged_sink_reads_live_slots_mask_and_bias(self):
        def attend(q, k, v, slots, mask, bias):
            def heads(bank):
                page = bank[slots].transpose(1, 2)
                return page[:, :, None].expand(2, 2, 3, *page.shape[2:]).reshape(2, 6, *page.shape[2:])

            scores = (q.float() @ heads(k).float().transpose(-1, -2)) * 0.125
            scores = scores.masked_fill(~mask, -torch.inf)
            sinks = bias.view(1, 6, 1, 1).expand(*scores.shape[:-1], 1)
            probs = torch.cat((scores, sinks), -1).softmax(-1)
            out = (probs[..., :-1] @ heads(v).float()).to(q.dtype)
            return out.transpose(1, 2).reshape(2, 4, -1)

        gen = torch.Generator(device="cuda").manual_seed(445)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.bfloat16)

        q, k, v = rand(2, 6, 4, 192), rand(151, 2, 192), rand(151, 2, 128)
        slots = torch.randint(-151, 151, (2, 132), generator=gen, device="cuda")
        slots[0, :2] = -151
        mask = rand(2, 1, 4, 132) > 0
        mask[1, 0, 2] = False
        bias = torch.linspace(-4, 8, 6, device="cuda")
        reports = []
        fast = autocompile.compile(attend, strict=True, dynamic=False, report=reports.append)
        for _ in range(2):
            expected = attend(q, k, v, slots, mask, bias)
            actual = fast(q, k, v, slots, mask, bias)
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
            self.assertEqual(actual[1, 2].count_nonzero().item(), 0)
            slots.copy_(slots.flip(1))
            bias.neg_()
            mask[0].logical_not_()
        self.assertIn("attention+sink+paged", reports[0].kernels)

    @torch.inference_mode()
    def test_dynamic_fp16_lengths_and_head_tails(self):
        def attend(q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        gen = torch.Generator(device="cuda").manual_seed(917)
        fast = autocompile.compile(attend, strict=True, dynamic=True)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float16)

        for length in (32, 48, 129, 256, 257):
            q, k, v = rand(1, 3, 5, 64), rand(1, 3, length, 64), rand(1, 3, length, 96)
            mask = rand(5, length) > 0
            mask[1] = False
            with sdpa_kernel(SDPBackend.MATH):
                expected = attend(q, k, v, mask)
            torch.testing.assert_close(fast(q, k, v, mask), expected, atol=0.001, rtol=0.002)

    @torch.inference_mode()
    def test_live_prefix_and_window_survive_cursor_mutation_and_replay(self):
        def attend(q, k, v, positions, sinks):
            slots = torch.arange(k.shape[-2], device=q.device)
            full = slots <= positions[:, None]
            sliding = full & (slots > positions[:, None] - 128)
            positions.add_(1)
            prefix = F.scaled_dot_product_attention(q, k, v, full, scale=.125)
            expanded = F.scaled_dot_product_attention(q, k, v, full[None, None], scale=.125)
            scores = (q.float() @ k.float().transpose(-1, -2)) * .125
            masked = torch.where(sliding, scores, -torch.inf)
            bias = sinks.view(1, 2, 1, 1).expand(*scores.shape[:-1], 1)
            probs = torch.cat((masked, bias), -1).softmax(-1)[..., :-1]
            return prefix, expanded, (probs @ v.float()).to(q.dtype), sliding

        gen = torch.Generator(device="cuda").manual_seed(548)
        plans = []
        fast = autocompile.compile(attend, strict=True, dynamic=False, report=plans.append)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            def rand(*shape):
                return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

            bias = torch.tensor([-4., 6.], device="cuda")
            for batch, rows, offset in ((1, 8, 0), (3, 8, 0), (3, 8, 1), (2, 25, 0)):
                q, v = rand(batch, 2, rows, 64), rand(batch, 2, 4096, 64)
                pos = torch.empty(rows, device="cuda", dtype=torch.long)
                k = rand(batch * 2 * 4096 * 64 + offset)[offset:].view(batch, 2, 4096, 64)
                pos.zero_()
                fast(q, k, v, pos, bias)
                self.assertEqual(plans[-1].kernels.count("attention+prefix"), 2)
                self.assertIn("attention+sink+window", plans[-1].kernels)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = fast(q, k, v, pos, bias)
                for cursors in ([-1, 0, 62, 63, 64, 127, 128, 4095], [4096, 4224, 2049, 191, 2, 11, 15, 16]):
                    pos.copy_(torch.tensor(cursors + list(range(8, rows)), device="cuda"))
                    ref_pos = pos.clone()
                    with sdpa_kernel(SDPBackend.MATH):
                        expected = attend(q, k, v, ref_pos, bias)
                    graph.replay()
                    torch.testing.assert_close(pos, ref_pos)
                    torch.testing.assert_close(actual, expected, atol=.004, rtol=.016)

    @torch.inference_mode()
    def test_shared_kv_heads_stream_partial_tiles_and_independent_queries(self):
        def attend(q, k, v, pos):
            keys = torch.arange(k.shape[2], device=k.device)
            valid = keys <= pos[:, None]
            local = valid & (keys > pos[:, None] - 99)
            return (F.scaled_dot_product_attention(q, k, v, valid, enable_gqa=True),
                    F.scaled_dot_product_attention(q, k, v, local, enable_gqa=True))

        gen = torch.Generator(device="cuda").manual_seed(341)

        def rand(*shape):
            return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

        fast = autocompile.compile(attend, strict=True, dynamic=False)
        for heads in (16, 32):
            q, k, v = rand(32, heads, 1, 128), rand(32, 8, 197, 128), rand(32, 8, 197, 128)
            pos = torch.tensor([82], device="cuda")
            for cursor in (82, 96, 0, -1, 196, 198):
                pos.fill_(cursor)
                with sdpa_kernel(SDPBackend.MATH):
                    ref = attend(q, k, v, pos)
                actual = fast(q, k, v, pos)
                torch.testing.assert_close(actual, ref, atol=.004, rtol=.016)
                if cursor < 0:
                    for y in actual:
                        self.assertEqual(y.count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_prefill_grouped_queries_partial_tiles_and_empty_rows(self):
        def attend(q, k, v, pos):
            slots = torch.arange(k.shape[2], device=k.device)
            valid = slots <= pos[:, None]
            local = valid & (slots > pos[:, None] - 31)
            return (F.scaled_dot_product_attention(q, k, v, valid[None, None], enable_gqa=True),
                    F.scaled_dot_product_attention(q, k, v, local, scale=.07, enable_gqa=True))

        gen = torch.Generator(device="cuda").manual_seed(803)
        for dtype, dim, width in ((torch.float16, 64, 64), (torch.bfloat16, 128, 128)):
            def rand(*shape):
                return torch.randn(*shape, device="cuda", dtype=dtype, generator=gen)

            q = rand(3, 83, 6, dim).transpose(1, 2)
            k = rand(3, 2, 101, dim + 1)[..., 1:]
            v = rand(3, 2, 101, width)
            pos = torch.arange(83, device="cuda").mul_(2).sub_(8)
            fast = autocompile.compile(attend, strict=True, dynamic=False)
            for cursors in (pos, pos.flip(0)):
                with sdpa_kernel(SDPBackend.MATH):
                    ref = attend(q, k, v, cursors)
                out = fast(q, k, v, cursors)
                torch.testing.assert_close(out, ref, rtol=.016, atol=.008 if dtype == torch.bfloat16 else .0015)
                for row in out:
                    self.assertEqual(row[:, :, cursors < 0].count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_causal_gqa_large_logits_and_top_left_rectangular_boundary(self):
        def attend(q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

        gen = torch.Generator(device="cuda").manual_seed(932)
        fast = autocompile.compile(attend, strict=True, dynamic=False)
        for dtype, keys, offset in ((torch.bfloat16, 96, 0), (torch.float16, 96, 0),
                                    (torch.bfloat16, 96, 1), (torch.bfloat16, 112, 0)):
            def rand(n, h):
                return torch.randn(2, n, h, 128 + offset, generator=gen, device="cuda",
                                   dtype=dtype)[..., offset:].transpose(1, 2)

            q, k, v = rand(96, 6), rand(keys, 2), rand(keys, 2)
            # A new maximum in each tile, with exp(logit) far outside FP32.
            q[..., 0] = 32
            k[..., ::16, 0] = torch.arange(keys // 16, device="cuda") + 32
            with sdpa_kernel(SDPBackend.MATH):
                expected = attend(q.float(), k.float(), v.float()).to(dtype)
            out = fast(q, k, v)
            torch.testing.assert_close(out, expected, rtol=.016, atol=.008 if dtype == torch.bfloat16 else .002)
            torch.testing.assert_close(out[:, :, 0], v[:, :, 0].repeat_interleave(3, dim=1), atol=0, rtol=0)

    @torch.inference_mode()
    def test_promoted_prefill_keeps_fp32_probabilities_and_per_row_sinks(self):
        def attend(q, k, v, pos, sink):
            slots = torch.arange(k.size(2), device=k.device)
            mask = (slots <= pos[:, None]) & (slots > pos[:, None] - 31)
            scores = (q.float() @ k.float().transpose(-1, -2)) * .07
            scores = torch.where(mask, scores, -torch.inf)
            if sink is None:
                return (scores.softmax(-1) @ v.float()).to(q.dtype)
            probs = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
            return (probs @ v.float()).to(q.dtype)

        gen = torch.Generator(device="cuda").manual_seed(101)
        fast = autocompile.compile(attend, strict=True, dynamic=False)
        for dtype in (torch.bfloat16, torch.float16):
            def rand(*shape):
                return torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)

            q, k, v = rand(2, 3, 69, 192), rand(2, 3, 79, 192), rand(2, 3, 79, 128)
            pos = torch.arange(69, device="cuda").mul_(2).sub_(3).flip(0)
            sink = rand(2, 3, 69, 1).float() * 6
            for bias in (sink, None):
                got = fast(q, k, v, pos, bias)
                ref = attend(q, k, v, pos, bias)
                torch.testing.assert_close(got, ref, atol=.001, rtol=.01, equal_nan=True)
                empty = got[:, :, pos < 0]
                if bias is None:
                    self.assertTrue(empty.isnan().all())
                else:
                    self.assertEqual(empty.count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_short_bfloat16_gqa(self):
        def attend(q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.17, enable_gqa=True)

        compiled = autocompile.compile(attend, strict=True)
        gen = torch.Generator(device="cuda").manual_seed(133)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=gen)

        for length, width, kind, unaligned in (
            (63, 128, "bool", False), (97, 192, "bias", False),
            (129, 192, None, False), (66, 128, "bias", True),
        ):
            with self.subTest(length=length, mask=kind):
                q = rand(2, 6, 1, width)
                # Interleaved KV heads, with an odd storage offset in the fallback case.
                k = rand(2, length, 2, width + int(unaligned)).transpose(1, 2)[..., int(unaligned):]
                v = rand(2, length, 2, 128).transpose(1, 2)
                mask = None
                if kind == "bool":
                    mask = (rand(1, 6, 1, length * 2) > 0)[..., 1::2]
                    mask[:, 0] = False
                    mask[:, 1] = False
                    mask[:, 1, :, -1] = True
                elif kind == "bias":
                    mask = rand(2, 6, 1, length * 2).float()[..., ::2]
                    mask[..., 1::3] = -torch.inf
                    mask[0, 2] = -torch.inf
                    mask[1, 4, :, -1] = torch.nan

                with sdpa_kernel(SDPBackend.MATH):
                    expected = attend(q, k, v, mask)
                actual = compiled(q, k, v, mask)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01, equal_nan=True)
                if kind == "bool":
                    self.assertEqual(actual[:, 0].count_nonzero().item(), 0)
                    torch.testing.assert_close(actual[:, 1], v[:, 0, -1:], rtol=0, atol=0)
