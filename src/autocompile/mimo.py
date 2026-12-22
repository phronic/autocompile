"""MiMo-V2.6-Flash-RL text inference with a fixed-capacity KV cache per request."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as collectives
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .quantized import _to_fnuz_, fp8_linear, mxfp4_moe


class _Checkpoint:
    def __init__(self, directory, device, stack, tp):
        self.directory, self.device, self.stack = directory, torch.device(device), stack
        self.fnuz = (self.device.type == 'cuda' and torch.version.hip
                     and torch.cuda.get_device_properties(self.device).gcnArchName.split(':')[0] == 'gfx942')
        self.files = {}
        self.workers = max(2, 8 // tp)
        self.reader = stack.enter_context(ThreadPoolExecutor(max_workers=self.workers))
        with (directory / 'model.safetensors.index.json').open() as f:
            self.index = json.load(f)['weight_map']

    def tensor(self, name):
        path = self.index[name]
        if path not in self.files:
            self.files[path] = self.stack.enter_context(safe_open(self.directory / path, framework='pt', device='cpu'))
        return self.files[path].get_tensor(name)

    def load(self, name, selection=...):
        return self.tensor(name)[selection].contiguous().to(self.device)


def _qkv(ckpt, prefix, rank, tp, heads, kv, d, dv):
    # Each training TP rank stored its own [Q,K,V] with its own scale grid;
    # the last scale tile can be partial even in the middle of the file.
    sizes = (heads // 4 * d, kv // 4 * d, kv // 4 * dv)
    shard = sum(sizes)
    tiles = (shard + 127) // 128
    weight = ckpt.tensor(prefix + '.weight')
    scales = ckpt.tensor(prefix + '.weight_scale_inv')
    if tp == 4:
        return (weight.narrow(0, rank * shard, shard).to(ckpt.device),
                scales.narrow(0, rank * tiles, tiles).to(ckpt.device), 128)

    # Intersect each local head range with the four checkpoint shards. Full
    # attention at TP8 replicates a KV head across consecutive pairs of ranks.
    parts, scale_parts = [], []
    base = 0
    block = 128 if all(n % 128 == 0 for n in sizes) and tp < 4 else 1
    for span, nheads, width in zip(sizes, (heads, kv, kv), (d, d, dv)):
        start = rank * nheads // tp * width
        stop = start + max(1, nheads // tp) * width
        for j in range(4):
            lo, hi = max(0, start - j * span), min(span, stop - j * span)
            if lo >= hi:
                continue
            lo, hi = base + lo, base + hi
            parts.append(weight[j * shard + lo:j * shard + hi])
            if block == 128:
                scale_parts.append(scales[j * tiles + lo // 128:j * tiles + hi // 128])
            else:
                idx = torch.arange(lo, hi) // 128 + j * tiles
                scale_parts.append(scales.index_select(0, idx))
        base += span
    return torch.cat(parts).to(ckpt.device), torch.cat(scale_parts).to(ckpt.device), block


class _Dense(nn.Module):
    def __init__(self, ckpt, prefix, cfg, rank, tp):
        super().__init__()
        width = cfg['intermediate_size'] // tp
        rows = slice(rank * width, (rank + 1) * width)
        blocks = slice(rows.start // 128, rows.stop // 128)
        for name in ('gate', 'up', 'down'):
            key = prefix + name + '_proj.'
            w = ckpt.load(key + 'weight', rows if name != 'down' else (slice(None), rows))
            s = ckpt.load(key + 'weight_scale_inv', blocks if name != 'down' else (slice(None), blocks))
            if ckpt.fnuz:
                w, s = _to_fnuz_(w, s)
            self.register_buffer(name, w)
            self.register_buffer(name + '_scale', s)

    def forward(self, x):
        gate = fp8_linear(x, self.gate, self.gate_scale, 128, 128)
        up = fp8_linear(x, self.up, self.up_scale, 128, 128)
        return fp8_linear(F.silu(gate) * up, self.down, self.down_scale, 128, 128)


class _Experts(nn.Module):
    def __init__(self, ckpt, prefix, cfg, rank, tp):
        super().__init__()
        self.top = cfg['num_experts_per_tok']
        self.register_buffer('router', ckpt.load(prefix + 'gate.weight'))
        self.register_buffer('correction', ckpt.load(prefix + 'gate.e_score_correction_bias'))
        experts, h = self.router.shape
        width = cfg['moe_intermediate_size'] // tp
        start = rank * width
        for name, shape in [('gu', (2 * width, h // 2)), ('gs', (2 * width, h // 32)),
                            ('down', (h, width // 2)), ('ds', (h, width // 32))]:
            self.register_buffer(name, torch.empty((experts, *shape), device=ckpt.device, dtype=torch.uint8))

        def sources(e):
            key = f'{prefix}experts.{e}.'
            for name in ('gate_proj.', 'up_proj.'):
                for suffix in ('weight', 'weight_scale'):
                    yield ckpt.tensor(key + name + suffix)[start:start + width]
            for suffix, pack in [('weight', 2), ('weight_scale', 32)]:
                yield ckpt.tensor(key + 'down_proj.' + suffix)[:, start // pack:(start + width) // pack]

        def copy(pair):
            (gu, gs, down, ds), src = pair
            dst = (gu[:width], gs[:width], gu[width:], gs[width:], down, ds)
            with torch.inference_mode():
                for out, view in zip(dst, src, strict=True):
                    out.copy_(view)

        banks = (self.gu, self.gs, self.down, self.ds)
        # Let CPU workers fault the actual slices in parallel, not the HIP
        # transfer path one tiny weight at a time. Overlap each batch with the
        # previous DMA; the events protect the two bounded pinned staging slots.
        count = ckpt.workers
        gpu = ckpt.device.type == 'cuda'
        if gpu:
            staging = [torch.empty((2, count, *b.shape[1:]), dtype=b.dtype, pin_memory=True) for b in banks]
            ready = (torch.cuda.Event(), torch.cuda.Event())
            stream = torch.cuda.current_stream(ckpt.device)
        for first in range(0, experts, count):
            end = min(first + count, experts)
            views = [tuple(sources(e)) for e in range(first, end)]
            if gpu:
                slot = (first // count) % 2
                ready[slot].synchronize()
                dst = [b[slot, :end-first] for b in staging]
            else:
                dst = [b[first:end] for b in banks]
            for _ in ckpt.reader.map(copy, zip(zip(*dst), views, strict=True)):
                pass
            if gpu:
                for bank, buf in zip(banks, dst, strict=True):
                    bank[first:end].copy_(buf, non_blocking=True)
                ready[slot].record(stream)

    def forward(self, x):
        return mxfp4_moe(x, self.router, self.correction, self.gu, self.gs, self.down, self.ds, self.top)


def _rms(x, weight, eps):
    f = x.float()
    return weight * (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rotate(x, cos, sin):
    d = cos.shape[-1]
    first = x[..., :d]
    a, b = first.chunk(2, -1)
    return torch.cat((first * cos + torch.cat((-b, a), -1) * sin, x[..., d:]), -1)


class _Layer(nn.Module):
    def __init__(self, ckpt, cfg, i, capacity, rank, tp, batch_size):
        super().__init__()
        self.capacity = capacity
        prefix = f'model.layers.{i}.'
        attn = prefix + 'self_attn.'
        self.swa = bool(cfg['hybrid_layer_pattern'][i])
        kind = 'swa_' if self.swa else ''
        heads, kv = cfg[kind + 'num_attention_heads'], cfg[kind + 'num_key_value_heads']
        self.d, self.dv = cfg[kind + 'head_dim'], cfg[kind + 'v_head_dim']
        self.heads, self.kv = heads // tp, max(1, kv // tp)
        self.tp, self.eps, self.value_scale = tp, cfg['layernorm_epsilon'], cfg['attention_value_scale']
        w, s, self.block = _qkv(ckpt, attn + 'qkv_proj', rank, tp, heads, kv, self.d, self.dv)
        if ckpt.fnuz:
            w, s = _to_fnuz_(w, s)
        self.register_buffer('qkv', w)
        self.register_buffer('scale', s)
        start, stop = rank * self.heads, (rank + 1) * self.heads
        self.register_buffer('o', ckpt.load(attn + 'o_proj.weight', (slice(None), slice(start * self.dv, stop * self.dv))))
        sink = (ckpt.load(attn + 'attention_sink_bias', slice(start, stop)).float()
                if cfg['add_' + ('swa' if self.swa else 'full') + '_attention_sink_bias'] else None)
        self.register_buffer('sink', sink)
        for name in ('input_layernorm', 'post_attention_layernorm'):
            self.register_buffer(name, ckpt.load(prefix + name + '.weight'))
        for name, d in [('keys', self.d), ('values', self.dv)]:
            self.register_buffer(name, self.o.new_zeros(batch_size * capacity, self.kv, d), persistent=False)
        mlp = _Experts if cfg['moe_layer_freq'][i] else _Dense
        self.mlp = mlp(ckpt, prefix + 'mlp.', cfg, rank, tp)

    def _sum(self, x):
        if self.tp == 1:
            return x
        return collectives.wait_tensor(collectives.all_reduce(x, 'sum', group=dist.group.WORLD))

    def _expand(self, bank, batch):
        length, d = self.capacity, bank.shape[-1]
        rows = bank[:batch * length].view(batch, length, self.kv, d)
        grouped = rows.transpose(1, 2).unsqueeze(2)
        return grouped.expand(batch, self.kv, self.heads // self.kv, length, d).reshape(batch, self.heads, length, d)

    def forward(self, x, positions, batch, cos, sin, allowed):
        h = _rms(x, self.input_layernorm, self.eps)
        qkv = fp8_linear(h, self.qkv, self.scale, self.block, 128)
        q, k, v = qkv.split((self.heads * self.d, self.kv * self.d, self.kv * self.dv), -1)
        q = _rotate(q.reshape(-1, self.heads, self.d), cos, sin)
        k = _rotate(k.reshape(-1, self.kv, self.d), cos, sin)
        self.keys.index_copy_(0, positions, k)
        self.values.index_copy_(0, positions, v.reshape(-1, self.kv, self.dv) * self.value_scale)
        q = q.view(batch, -1, self.heads, self.d).transpose(1, 2).float()
        scores = (q @ self._expand(self.keys, batch).float().transpose(-1, -2)) * (self.d ** -0.5)
        scores = torch.where(allowed, scores, -float('inf'))
        if self.sink is None:
            probs = scores.softmax(-1)
        else:
            sink = self.sink.view(1, self.heads, 1, 1).expand(*scores.shape[:-1], 1)
            probs = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        y = (probs @ self._expand(self.values, batch).float()).to(x.dtype)
        x = x + self._sum(F.linear(y.transpose(1, 2).reshape(x.shape[0], self.heads * self.dv), self.o))
        return x + self._sum(self.mlp(_rms(x, self.post_attention_layernorm, self.eps)))


class _Target(nn.Module):
    def __init__(self, ckpt, cfg, capacity, rank, tp, layers, batch_size):
        super().__init__()
        self.register_buffer('embedding', ckpt.load('model.embed_tokens.weight'))
        self.tp = tp
        vocab = cfg['vocab_size']
        if vocab % tp:
            raise ValueError('vocabulary must divide evenly across tensor-parallel ranks')
        shard = vocab // tp
        self.register_buffer('head', ckpt.load('lm_head.weight', slice(rank * shard, (rank + 1) * shard)))
        self.register_buffer('norm', ckpt.load('model.norm.weight'))
        self.eps, self.window = cfg['layernorm_epsilon'], cfg['sliding_window']
        self.capacity = capacity
        slots = torch.arange(capacity, device=ckpt.device)
        for kind in ('', 'swa_'):
            dim = int(cfg[kind + 'head_dim'] * cfg['partial_rotary_factor'])
            inv = 1.0 / (cfg[kind + 'rope_theta'] ** (torch.arange(0, dim, 2, device=ckpt.device).float() / dim))
            angle = torch.outer(slots.float(), inv)
            angle = torch.cat((angle, angle), -1)
            self.register_buffer(kind + 'cos', angle.cos().bfloat16(), persistent=False)
            self.register_buffer(kind + 'sin', angle.sin().bfloat16(), persistent=False)
        offsets = torch.arange(batch_size, device=ckpt.device)[:, None] * capacity
        self.register_buffer('offsets', offsets, persistent=False)
        self.layers = nn.ModuleList(_Layer(ckpt, cfg, i, capacity, rank, tp, batch_size) for i in range(layers))

    def forward(self, input_ids, positions, *, logits_to_keep=0):
        batch = 1 if input_ids.ndim == 1 else input_ids.shape[0]
        if (input_ids.ndim not in (1, 2) or not 1 <= batch <= self.offsets.shape[0]
                or positions.shape != (input_ids.shape[-1],) or logits_to_keep < 0):
            raise ValueError('expected [T] or [B,T] IDs, shared [T] positions and a nonnegative logits_to_keep')
        slots = torch.arange(self.capacity, device=positions.device)
        causal = slots <= positions[:, None]
        local = causal & (slots > positions[:, None] - self.window)
        # Project all tokens together. Only cache writes use physical offsets;
        # rotary angles and causal bounds stay relative to each request.
        write = rotary = positions
        if batch > 1:
            write = (self.offsets[:batch] + positions).flatten()
            rotary = positions.expand(batch, -1).reshape(-1)
        full = (self.cos[rotary].unsqueeze(1), self.sin[rotary].unsqueeze(1), causal)
        swa = (self.swa_cos[rotary].unsqueeze(1), self.swa_sin[rotary].unsqueeze(1), local)
        x = F.embedding(input_ids.flatten(), self.embedding)
        for layer in self.layers:
            x = layer(x, write, batch, *(swa if layer.swa else full))
        if 0 < logits_to_keep < input_ids.shape[-1]:
            x = x.view(batch, -1, x.shape[-1])[:, -logits_to_keep:].contiguous().flatten(0, 1)
        logits = F.linear(_rms(x, self.norm, self.eps), self.head)
        if self.tp > 1:
            shards = collectives.wait_tensor(collectives.all_gather_tensor(logits, 0, group=dist.group.WORLD))
            logits = shards.view(self.tp, *logits.shape).transpose(0, 1).reshape(x.shape[0], -1)
        return logits.view(batch, -1, logits.shape[-1]) if input_ids.ndim == 2 else logits


def load_model(directory, device, capacity, *, rank=0, tp=1, layers=None, batch_size=1):
    """Load the first `layers` decoder blocks (default: all). For TP, use WORLD.

    Feed a contiguous prefix starting at zero, then append at its live positions.
    IDs may be [T] or [B,T] with B <= batch_size. Requests have independent KV
    slots and share [T] positions (unique per call, in [0, capacity)). Returns
    BF16 logits for every ID, or only the last `logits_to_keep` per request.
    """
    directory = Path(directory)
    with (directory / 'config.json').open() as f:
        cfg = json.load(f)
    if tp not in (1, 2, 4, 8) or not 0 <= rank < tp:
        raise ValueError('expected TP 1, 2, 4 or 8 and a rank in [0, tp)')
    if not 1 <= capacity <= cfg['max_position_embeddings']:
        raise ValueError('capacity outside the configured context length')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    count = cfg['num_hidden_layers'] if layers is None else layers
    if not 1 <= count <= cfg['num_hidden_layers']:
        raise ValueError('layers outside the configured decoder depth')
    if not (cfg['attention_projection_layout'] == 'fused_qkv' and cfg['hidden_act'] == 'silu'
            and cfg['scoring_func'] == 'sigmoid' and cfg['topk_method'] == 'noaux_tc'
            and cfg['n_group'] == cfg['topk_group'] == 1 and cfg['norm_topk_prob']
            and cfg['routed_scaling_factor'] in (None, 1) and not cfg['n_shared_experts']):
        raise ValueError('unsupported MiMo attention or MoE configuration')
    with ExitStack() as stack:
        return _Target(_Checkpoint(directory, device, stack, tp), cfg, capacity, rank, tp, count, batch_size).eval()
