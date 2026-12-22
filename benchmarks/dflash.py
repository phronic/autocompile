"""PyTorch reference for one MiMo-V2.6 DFlash draft forward, not target verification.

Use the target embedding for one anchor, the trained mask for the other seven
tokens, and synthetic target features for both the 128-token prefix and newly
accepted context. Both context and draft tokens update the cache in place.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def rms(x, weight, eps):
    f = x.float()
    return weight * (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotate(x, cos, sin):
    d = cos.shape[-1]
    a, b = x[..., :d].chunk(2, -1)
    y = x[..., :d] * cos + torch.cat((-b, a), -1) * sin
    return torch.cat((y, x[..., d:]), -1)


class Layer(nn.Module):
    def __init__(self, cfg, state, i, length):
        super().__init__()
        self.eps = cfg['rms_norm_eps']
        self.heads = cfg['num_attention_heads']
        self.kv = cfg['num_key_value_heads']
        self.d = cfg['head_dim']
        self.scale = cfg['dflash_config']['attention_value_scale']
        prefix = f'layers.{i}.'
        for name in ('input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm',
                     'self_attn.k_norm', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                     'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
            self.register_buffer(name.split('.')[-1], state.pop(prefix + name + '.weight'))
        self.register_buffer('sink', state.pop(prefix + 'self_attn.attention_sink_bias').float())
        for name in ('keys', 'values'):
            cache = self.k_proj.new_empty(1, self.kv, length, self.d)
            self.register_buffer(name, cache)

    def update_cache(self, kv, positions, cos, sin):
        k = F.linear(kv, self.k_proj).view(1, -1, self.kv, self.d)
        v = F.linear(kv, self.v_proj).view(1, -1, self.kv, self.d)
        k = rotate(rms(k, self.k_norm, self.eps), cos, sin)
        self.keys.index_copy_(2, positions, k.transpose(1, 2))
        self.values.index_copy_(2, positions, (v * self.scale).transpose(1, 2))

    def forward(self, x, ctx, positions, cos, sin):
        def expand(cache):
            view = cache[:, :, None].expand(1, self.kv, self.heads // self.kv, *cache.shape[2:])
            return view.reshape(1, self.heads, -1, self.d)

        h = rms(x, self.input_layernorm, self.eps)
        kv = torch.cat((ctx, h), 1)
        q = F.linear(h, self.q_proj).view(1, -1, self.heads, self.d)
        q = rotate(rms(q, self.q_norm, self.eps), cos[:, -x.size(1):], sin[:, -x.size(1):])
        self.update_cache(kv, positions, cos, sin)
        scores = (q.transpose(1, 2).float() @ expand(self.keys).float().transpose(-1, -2)) * (self.d ** -0.5)
        sink = self.sink.view(1, self.heads, 1, 1).expand(*scores.shape[:-1], 1)
        p = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        y = (p @ expand(self.values).float()).to(x.dtype)
        x = x + F.linear(y.transpose(1, 2).reshape(1, x.size(1), -1), self.o_proj)
        h = rms(x, self.post_attention_layernorm, self.eps)
        return x + F.linear(F.silu(F.linear(h, self.gate_proj)) * F.linear(h, self.up_proj), self.down_proj)


class Draft(nn.Module):
    def __init__(self, cfg, state, length):
        super().__init__()
        self.eps = cfg['rms_norm_eps']
        for name in ('norm', 'hidden_norm', 'fc'):
            self.register_buffer(name, state.pop(name + '.weight'))
        self.layers = nn.ModuleList(Layer(cfg, state, i, length) for i in range(cfg['num_hidden_layers']))
        if state:
            raise ValueError(f'unused checkpoint tensors: {list(state)}')

    def forward(self, target_hidden, noise, positions, cos, sin):
        ctx = rms(F.linear(target_hidden, self.fc), self.hidden_norm, self.eps)
        x = noise
        for layer in self.layers:
            x = layer(x, ctx, positions, cos, sin)
        return rms(x, self.norm, self.eps)


def check_cache(actual, eager, full, positions):
    prefix = int(positions[0])

    def kv(net):
        return torch.stack([t for layer in net.layers for t in (layer.keys, layer.values)])

    got, original, precise = kv(actual), kv(eager), kv(full)
    if not torch.equal(got[..., :prefix, :], original[..., :prefix, :]):
        raise AssertionError('draft changed the KV prefix')

    # Check each layer and K/V separately, over just the newly written slots.
    def error(t):
        return (t[..., prefix:, :] - precise[..., prefix:, :]).flatten(1).norm(dim=1)

    if not (error(got) <= 1.5 * error(original)).all():
        raise AssertionError('draft cache exceeds eager BF16 error budget against FP32')


def workload(directory, rows):
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = Path(directory)
    cfg = json.loads((path / 'config.json').read_text())
    prefix = 128
    block, h = cfg['block_size'], cfg['hidden_size']
    length = prefix + rows + block
    if not 1 <= rows <= block or length > cfg['sliding_window']:
        raise ValueError('expected 1..block_size accepted context tokens within the draft window')
    state = load_file(path / 'dflash_draft_model.safetensors', device='cuda:0')
    model = Draft(cfg, state, length).eval()
    mask = torch.load(path / 'mask_embedding.pt', map_location='cpu', weights_only=True)
    if mask['mask_token_id'] != cfg['dflash_config']['mask_token_id']:
        raise ValueError('trained mask does not match checkpoint')
    noise = mask['embedding'].expand(1, block, h).contiguous()
    weight = 'model.embed_tokens.weight'
    index = json.loads((path.parent / 'model.safetensors.index.json').read_text())
    with safe_open(path.parent / index['weight_map'][weight], framework='pt') as shard:
        noise[0, :1].copy_(shard.get_slice(weight)[1000:1001])
    features = torch.randn(1, prefix + rows, model.fc.size(1), device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(length, device='cuda')
    rotary = int(cfg['head_dim'] * cfg['partial_rotary_factor'])
    inv = cfg['rope_theta'] ** (-torch.arange(0, rotary, 2, device='cuda').float() / rotary)
    angle = (pos[:, None] * inv).repeat(1, 2).view(1, -1, 1, rotary)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    ctx = rms(F.linear(features[:, :prefix], model.fc), model.hidden_norm, model.eps)
    for layer in model.layers:
        layer.update_cache(ctx, pos[:prefix], cos[:, :prefix], sin[:, :prefix])
    args = (features[:, prefix:], noise.to(model.fc), pos[prefix:], cos[:, prefix:], sin[:, prefix:])
    return model, [args], None
