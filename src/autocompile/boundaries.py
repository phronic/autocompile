"""Late schedule changes involving multiple live results or ordered effects."""

from collections import Counter
from dataclasses import replace

import torch

from .ir import Expr, Op, Tensor, tensors


def rotary_inputs(rot):
    expr, = rot.args
    if expr.kind != 'add' or not all(isinstance(e, Expr) and e.kind == 'mul' for e in expr.args):
        return None
    x, cos = expr.args[0].args
    swapped, sin = expr.args[1].args
    if (isinstance(swapped, Expr) and swapped.kind == 'rotate_half' and swapped.args == (x,)
            and all(isinstance(t, Tensor) and t.dtype == rot.out.dtype for t in (x, cos, sin))
            and x.shape == rot.out.shape):
        return x, cos, sin


def _rotary(proj, rot, join, offset, uses):
    # Partial NeoX: cat(x[:R] * cos + rotate_half(x[:R]) * sin, x[R:]).
    inputs = rotary_inputs(rot)
    if (inputs is None or len(join.args) != 2 or join.attrs['axis'] != 2 or join.args[0] != rot.out
            or uses[rot.out.storage] != 1 or len(join.out.shape) != 3 or not join.out.contiguous
            or rot.out.dtype != torch.bfloat16 or join.out.dtype != rot.out.dtype):
        return None
    x, cos, sin = inputs
    rows, heads, d = join.out.shape
    r = x.shape[-1]
    if not (x.shape == (rows, heads, r) and 0 < r < d and r % 16 == d % 16 == 0
            and cos.shape == sin.shape == (rows, 1, r) and cos.contiguous and sin.contiguous):
        return None
    tail = join.args[1]
    for t, start in ((x, offset), (tail, offset + r)):
        if (t.storage is not proj.out.storage or t.offset != start or
                any(n != 1 and s != want for n, s, want in zip(t.shape, t.stride, (proj.out.shape[1], d, 1)))):
            return None
    return cos, sin, r


def _qkv(ops, uses):
    # Match the exact read/write interval. No cache operation, unrelated
    # mutation or other reader may be crossed by a projection epilogue.
    if len(ops) < 8 or ops[-1].kind != 'index_copy_':
        return None
    interval = ops[-8:]
    if [op.kind for op in interval] != ['fp8_linear', 'map', 'cat', 'map', 'cat',
                                       'index_copy_', 'map', 'index_copy_']:
        return None
    proj, rq, q, rk, k, put_k, mul, put_v = interval
    if (len(proj.out.shape) != 2 or proj.args[3] is not None or put_k.attrs['axis'] != 0
            or put_v.attrs['axis'] != 0 or put_k.args[0] != put_v.args[0] or put_k.args[1] != k.out
            or put_v.args[1] != mul.out or mul.args[0].kind != 'mul' or uses[k.out.storage] != 1
            or uses[mul.out.storage] != 1 or put_k.out.storage is put_v.out.storage):
        return None
    v, factor = mul.args[0].args
    if not (isinstance(v, Tensor) and type(factor) is float and len(v.shape) == 3
            and v.storage is proj.out.storage and v.shape == mul.out.shape and v.dtype == mul.out.dtype):
        return None
    rows, n = proj.out.shape
    ids = put_k.args[0]
    if (ids.shape != (rows,) or not ids.contiguous or put_k.out.shape[0] != put_v.out.shape[0]
            or v.shape[0] != rows or v.shape[2] % 16 or len(q.out.shape) != 3 or len(k.out.shape) != 3):
        return None
    _, h, d = q.out.shape
    _, kv, dv = v.shape
    start = (h + kv) * d
    if (q.out.shape[0] != rows or k.out.shape != (rows, kv, d) or n != start + kv * dv
            or v.offset != start or any(m != 1 and s != want for m, s, want in zip(v.shape, v.stride, (n, dv, 1)))):
        return None
    qt = _rotary(proj, rq, q, 0, uses)
    if qt is None or qt != _rotary(proj, rk, k, h * d, uses):
        return None
    cos, sin, r = qt
    internal = sum(t.storage is proj.out.storage for op in interval[1:] for t in tensors(op.args))
    if uses[proj.out.storage] != internal:
        return None
    return Op('qkv_cache', (q.out, put_k.out, put_v.out), (*proj.args[:3], ids, cos, sin),
              dict(**proj.attrs, rotary=r, factor=factor))


def _rotary_cache(ops, uses):
    # Full-attention static caches advance an integer cursor between rotation
    # and append. Compute the destination first, then rotate K into the cache.
    if len(ops) < 4 or ops[-1].kind != 'index_copy_' or ops[-2].kind != 'index_copy_':
        return
    end = len(ops) - 2
    if end >= 5 and [op.kind for op in ops[end-3:end]] == ['arange', 'map', 'add_']:
        if any(t.dtype != torch.int64 for op in ops[end-3:end] for t in (*op.outputs, *tensors(op.args))):
            return
        end -= 3
    q, k = ops[end-2:end]
    if (q.kind != k.kind or q.kind not in ('map', 'norm_rope')
            or len(q.out.shape) != 4 or len(k.out.shape) != 4):
        return
    put_k, put_v = ops[-2:]
    pos, key = put_k.args
    ids, value = put_v.args
    batch, heads, seq, d = q.out.shape
    kv = k.out.shape[1]
    if not (all(type(n) is int for n in (batch, heads, kv, seq, d))
            and key == k.out and uses[key.storage] == 1
            and len(put_k.out.shape) == 4 and type(put_k.out.shape[2]) is int
            and key.shape == value.shape == (batch, kv, seq, d)
            and q.out.dtype == key.dtype == value.dtype and pos == ids and pos.shape == (seq,)
            and put_k.attrs['axis'] == put_v.attrs['axis'] == 2 and put_k.out.shape == put_v.out.shape
            and put_k.out.storage is not put_v.out.storage and batch * (heads + kv) < 2**31):
        return
    if q.kind == 'norm_rope':
        if seq != 1 or not value.contiguous or q.attrs != k.attrs or q.args[2:] != k.args[2:]:
            return
        cos, sin = q.args[2:]
        if any(t.shape[:-1] not in ((), (1,), (1, 1), (1, 1, 1), (batch, 1, 1)) for t in (cos, sin)):
            return
        args = (*q.args[:2], *k.args[:2], value, pos, cos, sin)
        kind = 'norm_cache'
    else:
        if (d not in (64, 128, 256) or q.out.dtype not in (torch.bfloat16, torch.float16)
                or not pos.contiguous or batch * seq * (heads + kv) >= 2**31):
            return
        qr, kr = rotary_inputs(q), rotary_inputs(k)
        if not qr or not kr or qr[1:] != kr[1:]:
            return
        query, cos, sin = qr
        if any(not t.shape or t.shape[-1] != d or t.stride[-1] != 1
               for t in (query, kr[0], value, cos, sin, q.out)):
            return
        args = (query, kr[0], value, pos, cos, sin)
        kind = 'rope_cache'
    if any(t.storage in (put_k.out.storage, put_v.out.storage, q.out.storage, k.out.storage) for t in tensors(args)):
        return
    del ops[end-2:end]
    ops[-2:] = [Op(kind, (q.out, put_k.out, put_v.out), args, q.attrs)]


def _finish_residual(prev, norm, uses):
    x, residual, weight, bias = norm.args
    if x == prev.out:
        x, residual = residual, x
    if not (residual == prev.out and uses[residual.storage] == 1 and x is not None
            and x.shape == prev.out.shape and norm.attrs['rms'] and bias is None
            and norm.attrs['width'] == prev.out.shape[-1] <= 8192):
        return None
    # The next layer consumes normalized activations AND the rounded residual.
    return replace(prev, outputs=(*norm.outputs, *prev.outputs[1:]), args=(*prev.args, x, weight),
                   attrs={**prev.attrs, **norm.attrs})


def boundaries(program):
    uses = Counter(t.storage for op in program.ops for t in tensors(op.args))
    uses.update(t.storage for t in program.outputs)
    uses.update(t.storage for op in program.ops for t in op.mutations)
    new = []
    for op in program.ops:
        if op.kind == 'topk' and op.attrs['k'] == 1:
            # Shard wide vocabulary rows, not just the projection that
            # generated them. The final reduction reads <= 256 packed keys.
            width = op.args[0].shape[-1]
            if type(width) is int and width >= 8192:
                tiles = min(256, (width + 511) // 512)
                scratch = Tensor.new(torch.int64, (*op.args[0].shape[:-1], tiles))
                op = replace(op, outputs=(*op.outputs, scratch))
        if new:
            prev = new[-1]
            producer = prev.kind == 'mxfp4_moe' or ('peers' in prev.attrs
                       and prev.out.shape[-1] == min(prev.out.size, 4096))
            if producer and op.kind == 'norm' and 'rms' not in prev.attrs:
                fused = _finish_residual(prev, op, uses)
                if fused:
                    new[-1] = fused
                    continue
            if (op.kind == 'all_reduce' and prev.kind in ('project', 'mxfp4_moe', 'fp8_linear')
                    and prev.out == op.args[0] and prev.out.contiguous and uses[prev.out.storage] == 1):
                if ('peers' in op.attrs and prev.kind == 'project' and prev.attrs['act'] == 'Linear'
                        and len(prev.outputs) == 1 and all(t is None for t in prev.args[2:])
                        and prev.out.size == prev.args[1].shape[0] and 512 <= prev.out.size <= 4096
                        and prev.args[1].shape[1] >= 512 and prev.args[1].shape[1] % 512 == 0):
                    # The output row feeds no other consumer. Let its wave
                    # reductions publish the tagged pairs directly to peers.
                    new.pop()
                    op = replace(op, args=prev.args[:2], attrs=dict(op.attrs, project=True))
                elif ('peers' in op.attrs and prev.kind == 'mxfp4_moe' and 'rms' not in prev.attrs
                      and prev.out.shape[0] == 1 and 512 <= prev.out.size <= 4096
                      and prev.attrs['inter'] < 1024 and 1 < prev.attrs['top'] <= 8):
                    # Eight columns x sixteen lanes per route fit in one
                    # workgroup. Drop both the route partials and local sum.
                    new.pop()
                    op = replace(op, args=prev.args, outputs=(op.out, *prev.outputs[1:-1]),
                                 attrs=dict(op.attrs, moe=prev.attrs))
                else:
                    # Send the producer directly into the fresh collective result.
                    # Its original output was private, so input semantics survive.
                    new[-1] = replace(prev, outputs=(op.out, *prev.outputs[1:]))
                    op = replace(op, args=(op.out,))
        new.append(op)
        fused = _qkv(new, uses)
        if fused:
            new[-8:] = [fused]
        elif op.kind == 'index_copy_':
            _rotary_cache(new, uses)
    return new
