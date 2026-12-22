"""Fuse live quantized weights by data flow, not model names or module types."""

from collections import Counter

import torch

from .ir import FP8, Op, Tensor, require, tensors


def packed_linear(p, out, x, weight, scale, indices):
    require(all(isinstance(t, Tensor) for t in (x, weight, scale, indices)), 'packed projection tensors')
    require(len(indices.shape) == 2 and len(weight.shape) == 3, 'packed projection rank')
    rows, top = indices.shape
    experts, width, half = weight.shape
    k = half * 2
    require(1 <= top <= min(32, experts) and experts <= 1024 and k % 32 == 0, 'packed projection geometry')
    require(x.dtype == out.dtype == torch.bfloat16 and weight.dtype == scale.dtype == torch.uint8
            and indices.dtype == torch.int64, 'MXFP4 requires BF16 inputs, byte weights/scales and int64 ids')
    require(x.shape in ((rows, k), (rows, top, k)) and scale.shape == (experts, width, k // 32)
            and out.shape == (rows, top, width) and out.contiguous, 'packed projection dimensions')
    return p.emit('mxfp4_linear', out, *map(p.dense, (x, weight, scale, indices)))


class _Mismatch(Exception):
    pass


def _check(ok):
    if not ok:
        raise _Mismatch


class _Match:
    def __init__(self, producer):
        self.producer = producer
        self.chain = set()

    def take(self, x, kind, *, view=False, output=0):
        _check(isinstance(x, Tensor))
        src = self.producer.get(x.storage)
        _check(src and src.kind == kind)
        y = src.outputs[output]
        _check(x == y or (view and x.contiguous and y.contiguous and x.offset == y.offset and x.size == y.size))
        self.chain.add(src)
        return src

    def expr(self, x, kind, *, view=False):
        expr, = self.take(x, 'map', view=view).args
        _check(expr.kind == kind)
        return expr.args

    def private(self, op, uses):
        # Returning top-k values, either expert projection, a view of a
        # transient, etc. must keep the unfused implementation live.
        reads = Counter(t.storage for node in (*self.chain, op) for t in tensors(node.args))
        return all(reads[t.storage] == uses[t.storage] for node in self.chain for t in node.outputs)


def _fp8(m, op):
    x, weight, *extra = op.args
    _check(op.attrs['act'] == 'Linear' and not any(v is not None for v in extra)
           and x.dtype == torch.bfloat16 and x.contiguous and len(weight.shape) == 2)
    n, k = weight.shape
    _check(k % 128 == 0)
    product, = m.expr(weight, 'cast')
    _check(product.shape == (n, k) and product.dtype == torch.float32)
    w, s = m.expr(product, 'mul', view=True)
    _check(isinstance(w, Tensor) and isinstance(s, Tensor))
    if s.shape == (n, k // 128, 128):
        w, s = s, w
    _check(w.shape == (n, k // 128, 128) and w.dtype == torch.float32
           and s.shape == (n, k // 128, 1) and s.dtype == torch.float32 and s.contiguous)
    raw, = m.expr(w, 'cast', view=True)
    _check(raw.shape == weight.shape and raw.dtype in FP8 and raw.contiguous)
    rows = m.producer.get(s.storage)
    block = 1
    if (rows and rows.kind == 'repeat_interleave' and rows.attrs == {'axis': 0, 'count': 128}
            and rows.out.contiguous and s.offset == 0 and rows.args[0].shape == ((n + 127) // 128, k // 128)
            and rows.args[0].contiguous):
        m.chain.add(rows)
        s, = rows.args
        block = 128
    return Op('fp8_linear', op.outputs, (x, raw, s, None, None), dict(block=block))


def _experts(m, op):
    y = op.out
    _check(y.dtype == torch.bfloat16 and y.contiguous and len(y.shape) == 2)
    rows, hidden = y.shape
    summed, = op.args[0].args
    combine = m.take(summed, 'sum')
    _check(combine.attrs['axis'] == 1 and summed.dtype == torch.float32 and summed.shape == y.shape)
    branch, mix = m.expr(combine.args[0], 'mul')
    _check(isinstance(branch, Tensor) and isinstance(mix, Tensor))
    if branch.shape[-1:] == (1,):
        branch, mix = mix, branch
    partial, = m.expr(branch, 'cast')
    down = m.take(partial, 'mxfp4_linear')
    act, dw, ds, ids = down.args
    experts, _, half = dw.shape
    top, inter = ids.shape[1], 2 * half
    _check(act.shape == (rows, top, inter) and partial.shape == (rows, top, hidden)
           and branch.dtype == torch.float32 and mix.shape == (rows, top, 1) and mix.dtype == torch.float32)
    active, up = m.expr(act, 'mul')
    _check(isinstance(active, Tensor) and isinstance(up, Tensor))
    if active.offset:
        active, up = up, active
    gate, = m.expr(active, 'silu')
    _check(isinstance(gate, Tensor))
    gu = m.producer.get(gate.storage)
    _check(gu and gu.kind == 'mxfp4_linear' and gu.out.shape == (rows, top, 2 * inter))
    m.chain.add(gu)
    x, gw, gs, gi = gu.args
    _check(x.shape == y.shape and gi == ids and gw.shape[0] == experts
           and gate == gu.out.view(act.shape, gu.out.stride)
           and up == gu.out.view(act.shape, gu.out.stride, inter))

    div = m.take(mix, 'map', view=True)
    _check(div.args[0].kind in ('div', 'truediv') and div.out.shape == ids.shape)
    picked, denom = div.args[0].args
    total, eps = m.expr(denom, 'add')
    _check(eps == 1e-20 and isinstance(total, Tensor) and total.shape == (rows, 1))
    row_sum = m.take(total, 'sum')
    _check(row_sum.attrs['axis'] == 1 and row_sum.args == (picked,))
    gather = m.take(picked, 'gather')
    scores, selected = gather.args
    _check(selected == ids and gather.attrs['axis'] == 1 and scores.dtype == torch.float32)
    topk = m.take(ids, 'topk', output=1)
    ranked, bias = m.expr(topk.args[0], 'add')
    _check(ranked == scores and isinstance(bias, Tensor) and bias.dtype == torch.float32
           and bias.shape == (experts,) and bias.contiguous)
    logits, = m.expr(scores, 'sigmoid')
    router = m.take(logits, 'project')
    rx, rw, *extra = router.args
    _check(router.attrs['act'] == 'Linear' and all(t is None for t in extra))
    source, = m.expr(rx, 'cast')
    weights, = m.expr(rw, 'cast')
    _check(source == x and weights.shape == (experts, hidden) and weights.contiguous
           and weights.dtype == torch.bfloat16 and rx.dtype == rw.dtype == torch.float32)
    scratch = (Tensor.new(torch.float32, (rows, experts)), Tensor.new(torch.int64, ids.shape),
               Tensor.new(torch.float32, ids.shape), Tensor.new(torch.bfloat16, act.shape),
               Tensor.new(torch.bfloat16, partial.shape))
    return Op('mxfp4_moe', (y, *scratch), (x, weights, bias, gw, gs, dw, ds),
              dict(inter=inter, experts=experts, top=top))


def quantize(op, producer, uses, dead):
    if op.kind == 'project':
        pattern = _fp8
    elif op.kind == 'map' and op.args[0].kind == 'cast':
        pattern = _experts
    else:
        return op
    m = _Match(producer)
    try:
        new = pattern(m, op)
    except _Mismatch:
        return op
    if not m.private(op, uses):
        return op
    dead.update(m.chain)
    return new
