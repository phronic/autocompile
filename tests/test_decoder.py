"""A standalone decoder: grouped attention, local/global masks and routed experts."""

import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

import autocompile


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(64, 8, bias=False)
        self.gate_up = nn.Parameter(torch.randn(8, 96, 64) / 8)
        self.down = nn.Parameter(torch.randn(8, 64, 48) / 8)
        self.register_buffer("correction", torch.linspace(-0.1, 0.1, 8))

    def forward(self, x):
        flat = x.reshape(-1, 64)
        scores = self.router(flat).sigmoid()
        _, ids = torch.topk(scores + self.correction, 2, dim=-1)
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        ids = ids.reshape(-1)
        rows = flat.repeat_interleave(2, dim=0)
        gu = torch.bmm(self.gate_up[ids], rows.unsqueeze(-1)).squeeze(-1)
        gate, up = gu.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        y = torch.bmm(self.down[ids], hidden.unsqueeze(-1)).squeeze(-1)
        return (y.view(-1, 2, 64) * weights.unsqueeze(-1)).sum(dim=1).view_as(x)


def rotary(x, cos, sin):
    rotated = torch.cat((-x[..., 8:], x[..., :8]), dim=-1)
    return x * cos + rotated * sin


class Block(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.pre = nn.RMSNorm(64, eps=1e-6)
        self.qkv = nn.Linear(64, 120, bias=False)
        self.out = nn.Linear(48, 64, bias=False)
        self.post = nn.RMSNorm(64, eps=1e-6)
        self.mlp = Experts() if window else nn.Sequential(nn.Linear(64, 97), nn.SiLU(), nn.Linear(97, 64))
        self.window = window
        self.register_buffer("keys", torch.zeros(1, 2, 17, 16))
        self.register_buffer("values", torch.zeros(1, 2, 17, 12))
        self.register_buffer("slots", torch.arange(17))

    def forward(self, x, pos, cos, sin):
        q, k, v = self.qkv(self.pre(x)).split((64, 32, 24), -1)
        q = rotary(q.view(1, -1, 4, 16).transpose(1, 2), cos, sin)
        k = rotary(k.view(1, -1, 2, 16).transpose(1, 2), cos, sin)
        v = v.view(1, -1, 2, 12).transpose(1, 2)
        self.keys.index_copy_(2, pos, k)
        self.values.index_copy_(2, pos, v)
        allowed = self.slots <= pos[:, None]
        if self.window:
            allowed = allowed & (self.slots > pos[:, None] - self.window)
        y = F.scaled_dot_product_attention(q, self.keys, self.values, attn_mask=allowed, enable_gqa=True)
        x = x + self.out(y.transpose(1, 2).reshape(1, -1, 48))
        return x + self.mlp(self.post(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(113, 64)
        self.layers = nn.ModuleList([Block(0), Block(4)])
        self.norm = nn.RMSNorm(64)
        self.head = nn.Linear(64, 113, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("freq", torch.linspace(0.01, 1.0, 8))
        self.register_buffer("length", torch.zeros((), dtype=torch.long))

    def forward(self, tokens):
        pos = torch.arange(tokens.size(1), device=tokens.device) + self.length
        self.length.add_(tokens.size(1))
        angles = pos[:, None].float() * self.freq
        phase = torch.cat((angles, angles), -1)
        cos, sin = phase.cos(), phase.sin()
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x, pos, cos, sin)
        logits = self.head(self.norm(x))
        return {"logits": logits, "next": logits[:, -1].argmax(-1, keepdim=True)}

    def step(self, ids):
        return self(tokens=ids)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm required")
class DecoderTest(unittest.TestCase):
    @torch.no_grad()
    def test_cache_append_uses_old_slot_and_publishes_all_writes(self):
        def step(cursor, keys, values, row):
            pos = torch.arange(1, device=row.device) + cursor
            cursor.add_(1)
            keys.index_copy_(2, pos, row)
            values.index_copy_(2, pos, row + 7)
            cursor.add_(1)
            return keys[:, :, :2], pos, cursor + 1

        cursor = torch.zeros((), device="cuda", dtype=torch.long)
        keys = torch.full((1, 8, 17, 128), -1., device="cuda")
        values = torch.full_like(keys, -2.)
        expected = tuple(t.clone() for t in (cursor, keys, values))
        fast = autocompile.compile(step, strict=True, dynamic=False)
        for i in range(2):
            row = torch.arange(1024, device="cuda", dtype=keys.dtype).reshape(1, 8, 1, 128) + i
            versions = [t._version for t in (cursor, keys, values)]
            out = fast(cursor, keys, values, row)
            torch.testing.assert_close(out, step(*expected, row))
            torch.testing.assert_close((cursor, keys, values), expected)
            self.assertEqual([t._version - v for t, v in zip((cursor, keys, values), versions)], [2, 1, 1])

    @torch.no_grad()
    def test_prefill_decode_and_verify_share_state(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1701)
            eager = Decoder().eval().cuda()
        model = copy.deepcopy(eager)
        reports = []
        compiled = autocompile.compile(model, strict=True, report=reports.append)
        self.assertIs(compiled, model)
        self.assertIs(compiled.head.weight, compiled.embed.weight)
        self.assertEqual(tuple(compiled.state_dict()), tuple(eager.state_dict()))
        version = model.layers[1].keys._version
        for ids in ([3, 9, 8, 1, 5], [6], [21], [44, 71, 52], [16]):
            tokens = torch.tensor([ids], device="cuda")
            expected = eager.step(tokens)
            result = compiled.step(tokens)
            torch.testing.assert_close(result, expected, atol=3e-5, rtol=1e-4)
            torch.testing.assert_close(compiled.length, eager.length)
            for layer, ref in zip(compiled.layers, eager.layers):
                torch.testing.assert_close(layer.keys, ref.keys, atol=5e-6, rtol=1e-4)
                torch.testing.assert_close(layer.values, ref.values, atol=5e-6, rtol=1e-4)
        self.assertGreater(model.layers[1].keys._version, version)
        self.assertTrue(reports)
        for plan in reports:
            self.assertEqual(plan.backend, "hip")
            self.assertIn("expert+swiglu", plan.kernels)
            self.assertIn("attention", plan.kernels)
            self.assertNotIn("matmul", plan.kernels)
            self.assertTrue(plan.source.is_file())
