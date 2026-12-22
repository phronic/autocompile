"""Legalize fusions on storage uses, including returned views and side effects."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import torch

from .boundaries import boundaries, rotary_inputs
from .ir import Expr, Op, Tensor, contiguous_strides, tensors
from .packing import pack_projections, parameter_slots
from .quant_fusion import quantize


def _project(out, args, **attrs):
    return Op("project", (out,), args, attrs)


def _routed(op, producer, uses, dead):
    # bmm(W[expert_ids], x.unsqueeze(-1)): never materialize the expert weights.
    w, x = op.args
    lookup = producer.get(w.storage)
    if not (lookup and lookup.kind == "lookup" and len(lookup.args) == 2
            and lookup.out == w and uses[w.storage] == 1
            and lookup.attrs["wrap"] and len(w.shape) == len(x.shape) == 3
            and x.shape[-1] == 1 and x.contiguous):
        return op
    bank, ids = lookup.args
    if not (len(bank.shape) == 3 and bank.contiguous and ids.dtype == torch.int64
            and len(ids.shape) == 1 and ids.contiguous):
        return op
    repeat = 1
    expand = producer.get(x.storage)
    if (expand and expand.kind == "repeat_interleave" and expand.attrs["axis"] == 0
            and uses[x.storage] == 1 and expand.out.shape == x.shape[:2]
            and expand.args[0].contiguous):
        x, repeat = expand.args[0], expand.attrs["count"]
        dead.add(expand)
    dead.add(lookup)
    return _project(op.out, (x, bank, None, None, None, None, ids), act="Linear",
                    experts=bank.shape[0], repeat=repeat)


def _rotate(op, producer, uses, dead):
    if len(op.args) != 2 or op.attrs["axis"] != len(op.out.shape) - 1:
        return op
    neg, left = op.args
    minus = producer.get(neg.storage)
    if not (minus and minus.kind == "map" and minus.out == neg and uses[neg.storage] == 1
            and minus.args[0].kind == "neg"):
        return op
    right, = minus.args[0].args
    if not (left.storage is right.storage and left.shape == right.shape and left.stride == right.stride
            and right.offset == left.offset + left.shape[-1] * left.stride[-1]):
        return op
    full = left.view(op.out.shape, left.stride)
    dead.add(minus)
    return Op("map", op.outputs, (Expr("rotate_half", (full,), full.dtype),))


def _norm_cat(op, available, uses, dead):
    if not op.out.contiguous or op.attrs["axis"] != len(op.out.shape) - 1:
        return op
    norms = []
    for t in op.args:
        n = available.get(t.storage)
        if (not n or t != n.out or not n.attrs["rms"] or n.args[1] is not None
                or n.attrs["width"] != t.shape[-1]
                or t.shape[:-1] != op.out.shape[:-1]):
            return op
        norms.append(n)
    if len(set(norms)) != len(norms):
        return op
    keep = tuple(uses[n.out.storage] > 1 for n in norms)
    dead.update(norms)
    return Op("norm_cat", (op.out, *(n.out for n, k in zip(norms, keep) if k)),
              tuple(t for n in norms for t in (n.args[0], n.args[2])),
              dict(keep=keep, widths=tuple(n.attrs["width"] for n in norms),
                   eps=tuple(n.attrs["eps"] for n in norms),
                   round_norm=tuple(n.attrs.get("round_norm", False) for n in norms)))


def _whole(x, op):
    return (x.contiguous and x.offset == 0 and x.size == op.out.size
            and op.out.contiguous and x.storage is op.out.storage)


def _gate(op, producer, uses, dead):
    # Both separate Linear gate/up (Llama) and packed chunk(2) (MiMo and MoE).
    expr = op.args[0]
    if expr.kind == "activation_bf16":
        expr, = expr.args
    if expr.kind != "mul":
        return op
    a, b = expr.args
    # A fused gate has no intermediate 16-bit SiLU tensor. Keep the two
    # distinct rounding contracts even when both projections disappear.
    wide = isinstance(a, Expr) and a.kind == "fast_silu"
    if wide:
        a, = a.args
    if not (isinstance(a, Tensor) and isinstance(b, Tensor) and op.out.contiguous
            and a.shape == b.shape == op.out.shape and a.dtype == b.dtype == op.out.dtype):
        return op
    for active, up in (((a, b),) if wide else ((a, b), (b, a))):
        if wide:
            gate = active
        else:
            silu = producer.get(active.storage)
            if not (silu and silu.kind == "map" and silu.args[0].kind == "silu"
                    and silu.out == active and uses[active.storage] == 1):
                continue
            gate, = silu.args[0].args
        g, u = producer.get(gate.storage), producer.get(up.storage)
        if (not wide and g and u and g.kind == u.kind == "fp8_linear" and g.attrs == u.attrs
                and g.args[0] == u.args[0] and g.args[1].dtype == u.args[1].dtype
                and g.out == gate and u.out == up and uses[gate.storage] == uses[up.storage] == 1):
            dead.update((silu, g, u))
            return replace(g, outputs=op.outputs, args=(*g.args[:3], *u.args[1:3]))
        if not all(t and t.kind == "project" and t.attrs["act"] == "Linear" for t in (g, u)):
            continue
        x, w, bias, _, _, _, ids = g.args
        n, k = up.shape[-1], w.shape[-1]
        if g is u:
            strides = contiguous_strides((*up.shape[:-1], 2 * n))
            if not (uses[up.storage] == 2 and gate.offset == 0 and up.offset == n
                    and w.shape[-2] == 2 * n and g.out.size == 2 * op.out.size
                    and all(d == 1 or s == t == expected for d, s, t, expected in
                            zip(up.shape, up.stride, gate.stride, strides))):
                continue
            wu = w.view((n, k), (k, 1), n * k)
            w = w.view((n, k), (k, 1))
            bu = bias.view((n,), (1,), n) if bias is not None else None
            bias = bias.view((n,), (1,)) if bias is not None else None
        else:
            if not (ids is None and u.args[6] is None and x == u.args[0]
                    and uses[gate.storage] == uses[up.storage] == 1
                    and _whole(gate, g) and _whole(up, u)):
                continue
            wu, bu = u.args[1:3]
        dead.update((g, u))
        if not wide:
            dead.add(silu)
        act = "SwiGLUFloat" if wide else "SwiGLU"
        return _project(op.out, (x, w, bias, wu, bu, None, ids), **{**g.attrs, "act": act})
    return op


def _rms_chain(op, producer, uses, dead):
    # Recognize w * (float(x) * rsqrt(mean(float(x)**2) + eps)).to(x.dtype).
    # None of the skipped intermediates may be observed by another consumer.
    def match(t, kind, count=1):
        if not isinstance(t, Tensor) or uses[t.storage] != count:
            return None
        prev = producer.get(t.storage)
        if (prev and prev.out == t and prev.kind == "map"
                and prev.args[0].kind == kind):
            return prev

    y = op.out
    if not y.dtype.is_floating_point or not y.shape or not y.contiguous or y.size // y.shape[-1] >= 2**31:
        return op
    for weight, value in (op.args[0].args, op.args[0].args[::-1]):
        if not (isinstance(weight, Tensor) and weight.shape == y.shape[-1:]
                and weight.dtype == y.dtype and weight.contiguous):
            continue
        chain = []
        if y.dtype != torch.float32:
            cast = match(value, "cast")
            if not cast:
                continue
            chain.append(cast)
            value, = cast.args[0].args
        product = match(value, "mul")
        if not product or value.dtype != torch.float32 or value.shape != y.shape:
            continue
        x, inv = product.args[0].args
        rsqrt = match(inv, "rsqrt")
        if not rsqrt or not isinstance(x, Tensor) or x.shape != y.shape or x.dtype != torch.float32:
            continue
        add = match(rsqrt.args[0].args[0], "add")
        if not add:
            continue
        variance, eps = add.args[0].args
        if not isinstance(variance, Tensor) or type(eps) is not float:
            continue
        mean = producer.get(variance.storage)
        if not (mean and mean.kind == "mean" and mean.out == variance and uses[variance.storage] == 1
                and mean.attrs["axis"] == len(y.shape) - 1 and variance.shape == y.shape[:-1] + (1,)
                and variance.dtype == torch.float32):
            continue
        square = match(mean.args[0], "pow") or match(mean.args[0], "square")
        if not square or square.args[0].args not in ((x, 2), (x,)):
            continue
        if y.dtype != torch.float32:
            promote = match(x, "cast", count=2)
            if not promote:
                continue
            chain.append(promote)
            x, = promote.args[0].args
        if not isinstance(x, Tensor) or x.dtype != y.dtype or not x.contiguous:
            continue
        dead.update((*chain, product, rsqrt, add, mean, square))
        return Op("norm", (y,), (x, None, weight, None),
                  dict(width=y.shape[-1], rms=True, eps=eps, round_norm=True))
    return op


def _manual_attention(op, producer, uses, dead):
    # Match softmax(mask(Q @ K.T * scale) [, sink])[..., :S] @ V. A sink
    # normalizes the probabilities but contributes no value to the numerator.
    # Only combine fp32 matmuls: materialized half probabilities are observable
    # as a separate rounding step, unlike the SDPA contract.
    prob, v = op.args
    if len(prob.shape) != 4 or len(v.shape) != 4 or prob.dtype != torch.float32:
        return op
    b, h, t, s = prob.shape
    if v.shape[:3] != (b, h, s) or max(b, h) > 65535 or v.shape[-1] > 256:
        return op

    def source(x, kind):
        if not isinstance(x, Tensor) or uses[x.storage] != 1:
            return None
        src = producer.get(x.storage)
        if src and src.kind == kind and src.out == x:
            return src

    softmax = producer.get(prob.storage)
    if not (softmax and softmax.kind == "softmax" and uses[prob.storage] == 1):
        return op
    chain = [softmax]
    scores, = softmax.args
    sink = mask = None
    if prob != softmax.out:
        cat = source(scores, "cat")
        if not (cat and cat.attrs["axis"] == 3 and len(cat.args) == 2
                and cat.args[0].shape == prob.shape and cat.args[1].shape == (b, h, t, 1)
                and prob == softmax.out.view(prob.shape, softmax.out.stride)):
            return op
        scores, sink = cat.args
        chain.append(cat)

    masked = source(scores, "map")
    if masked and masked.args[0].kind == "where":
        mask, yes, no = masked.args[0].args
        if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
            return op
        if no == -float("inf"):
            scores = yes
        elif yes == -float("inf"):
            invert = source(mask, "map")
            if not invert or invert.args[0].kind != "logical_not":
                return op
            mask, = invert.args[0].args
            if mask.dtype != torch.bool:
                return op
            scores = no
            chain.append(invert)
        else:
            return op
        chain.append(masked)

    scale = 1.
    scaled = source(scores, "map")
    if scaled and scaled.args[0].kind == "mul":
        scores, scale = scaled.args[0].args
        if type(scale) not in (int, float):
            return op
        chain.append(scaled)
    dot = source(scores, "matmul")
    if not dot or scores.shape != prob.shape:
        return op
    q, kt = dot.args
    if not (len(q.shape) == 4 and q.shape[:3] == (b, h, t)
            and q.shape[-1] <= 256 and kt.shape == (b, h, q.shape[-1], s)):
        return op
    k = kt.view((b, h, s, q.shape[-1]), (*kt.stride[:2], kt.stride[3], kt.stride[2]))
    dead.update((*chain, dot))
    return Op("attention", op.outputs, (q, k, v, mask, sink),
              dict(causal=False, scale=scale, manual=True))


def _promoted_attention(op, producer, uses, dead):
    # Float QK, softmax and PV with a half-precision result. The kernel loads
    # half inputs into FP32 registers; it must not round the probabilities.
    result, = op.args[0].args
    if not isinstance(result, Tensor) or op.out.dtype not in (torch.float16, torch.bfloat16):
        return op
    attn = producer.get(result.storage)
    if not (attn and attn.kind == "attention" and attn.attrs["manual"] and result == attn.out
            and uses[result.storage] == 1 and result.shape == op.out.shape):
        return op
    inputs, casts = [], []
    for t in attn.args[:3]:
        cast = producer.get(t.storage)
        if not (cast and cast.kind == "map" and cast.out == t and uses[t.storage] == 1
                and cast.args[0].kind == "cast"):
            return op
        src, = cast.args[0].args
        if not (isinstance(src, Tensor) and src.dtype == op.out.dtype and src.shape == t.shape):
            return op
        inputs.append(src)
        casts.append(cast)
    dead.update((attn, *casts))
    return replace(attn, outputs=op.outputs, args=(*inputs, *attn.args[3:]))


def _paged_attention(op, producer, uses, dead):
    # cache[slots] in slot-major layout, transposed to [B,Hkv,S,D].
    # Both top-left and bottom-right causal attention can skip keys, but
    # a gather must still validate those indices. Keep the separate lookup.
    if op.attrs["causal"] or op.attrs.get("window", -1) >= 0:
        return op
    q, k, v, mask, sink = op.args
    pages, gathers, slots = [], [], None
    for t in (k, v):
        src = producer.get(t.storage)
        if not (src and src.kind == "lookup" and len(src.args) == 2 and src.attrs["wrap"]
                and uses[t.storage] == 1 and t.offset == 0 and src.out.contiguous):
            return op
        bank, ids = src.args
        b, h, s, d = t.shape
        if not (len(bank.shape) == 3 and bank.shape[1:] == (h, d)
                and ids.contiguous and ids.size == b * s
                and all(n == 1 or stride == expected for n, stride, expected in
                        zip(t.shape, t.stride, (s * h * d, d, h * d, 1)))):
            return op
        if slots is not None and (slots != ids or pages[0].shape[0] != bank.shape[0]):
            return op
        slots = ids
        pages.append(bank)
        gathers.append(src)
    dead.update(gathers)
    return replace(op, args=(q, *pages, mask, sink, slots))


def _attention_layout(op, producer, uses, dead):
    # Elide transpose(1,2).reshape(...) by writing heads in token-major order.
    x, = op.args
    attn = producer.get(x.storage)
    if not (attn and attn.kind == "attention" and uses[x.storage] == 1
            and op.out.contiguous and attn.out.contiguous and x.offset == 0):
        return op
    b, h, m, d = attn.out.shape
    if x.shape != (b, m, h, d) or x.stride != (h*m*d, d, m*d, 1):
        return op
    dst = op.out.view(attn.out.shape, (m*h*d, d, h*d, 1))
    dead.add(attn)
    return replace(attn, outputs=(dst,))


def _grouped_attention(op, producer, uses, dead):
    # Undo expand(..., n_rep, ...).reshape(...) without ever duplicating KV.
    q, key, value, mask, sink = op.args
    originals, copies = [], []
    for t in (key, value):
        copy = producer.get(t.storage)
        if not (copy and copy.kind == "copy" and copy.out == t and uses[t.storage] == 1):
            return op
        x, = copy.args
        if len(x.shape) != 5 or x.stride[2] != 0:
            return op
        b, heads, repeat, seq, d = x.shape
        if t.shape != (b, heads * repeat, seq, d):
            return op
        originals.append(x.view((b, heads, seq, d), x.stride[:2] + x.stride[3:]))
        copies.append(copy)
    if originals[0].shape[1] != originals[1].shape[1]:
        return op
    dead.update(copies)
    return replace(op, args=(q, *originals, mask, sink))


def _norm_rope(op, producer, uses, dead):
    # RMS-normalized Q/K, followed by NeoX rotation of the entire head
    # or a prefix and a cat with the untouched remainder.
    y = op.out
    if len(y.shape) != 4 or y.dtype not in (torch.float16, torch.bfloat16):
        return op
    d = y.shape[-1]
    if type(d) is not int or d % 64 or d > 256 or not y.contiguous:
        return op
    partial = op.kind == "cat"
    rot = op
    if partial:
        if len(op.args) != 2 or op.attrs["axis"] != 3:
            return op
        prefix, tail = op.args
        rot = producer.get(prefix.storage)
        if not (rot and rot.kind == "map" and rot.out == prefix and uses[prefix.storage] == 1):
            return op
    inputs = rotary_inputs(rot)
    if inputs is None:
        return op
    x, cos, sin = inputs
    if not (x.dtype == y.dtype and x.offset == 0
            and all(n == 1 or s == t for n, s, t in zip(x.shape, x.stride, y.stride))):
        return op
    r = x.shape[-1]
    if type(r) is not int or r not in (32, 64, 128, 256):
        return op
    # A singleton token axis can move across heads without reordering rows.
    # The preceding stride check excludes actual token/head transposes.
    norm = producer.get(x.storage)
    if not (norm and norm.kind == "norm" and norm.attrs["rms"] and norm.attrs["width"] == d
            and norm.out.size == y.size and norm.out.contiguous and norm.args[1] is None
            and uses[x.storage] == 2 + partial):
        return op
    if partial:
        if tail != norm.out.view(tail.shape, y.stride, r):
            return op
        dead.add(rot)
    dead.add(norm)
    return Op("norm_rope", op.outputs, (norm.args[0], norm.args[2], cos, sin), dict(**norm.attrs, rotary=r))


def _residual_norm(op, prev, uses, dead):
    x, _, weight, bias = op.args
    if not (prev and prev.kind == "map" and prev.args[0].kind == "add" and _whole(x, prev)):
        return op
    a, b = prev.args[0].args
    if not all(isinstance(t, Tensor) and t.contiguous and t.shape == prev.out.shape
               and t.dtype == x.dtype for t in (a, b)):
        return op
    # When the next residual branch needs the sum, publish it alongside the norm.
    outputs = (op.out, prev.out) if uses[x.storage] > 1 else op.outputs
    dead.add(prev)
    return replace(op, outputs=outputs, args=(a, b, weight, bias))


_ACT = {"relu": "Relu", "silu": "Silu", "gelu": "Gelu", "tanh_gelu": "TanhGelu"}


def _epilogue(op, producer, uses, dead):
    expr, = op.args
    if expr.kind not in _ACT and expr.kind != "add":
        return op
    if not op.out.contiguous or not all(
        isinstance(v, Tensor) and v.shape == op.out.shape and v.dtype == op.out.dtype and v.contiguous
        for v in expr.args
    ):
        return op
    for i, x in enumerate(expr.args):
        proj = producer.get(x.storage)
        if not (proj and proj.kind == "project" and uses[x.storage] == 1
                and proj.args[5] is None and _whole(x, proj)):
            continue
        if expr.kind == "add":
            args = (*proj.args[:5], expr.args[1 - i], proj.args[6])
            fused = replace(proj, outputs=op.outputs, args=args)
        elif proj.attrs["act"] == "Linear":
            fused = replace(proj, outputs=op.outputs, attrs={**proj.attrs, "act": _ACT[expr.kind]})
        else:
            continue
        dead.add(proj)
        return fused
    return op


def _narrow_rows(program):
    """Push a common [:, start:stop, :] demand through row-local operations.

    In particular, last-token logits need the prompt's KV writes but not its
    entire final MLP. A returned alias, mutation, or conflicting read blocks
    shrinking that storage. Never move a read past its original instruction.
    """
    if program.symbols:
        return
    wanted = {x.storage: None for x in program.outputs}
    for op in program.ops:
        for x in op.mutations:
            wanted[x.storage] = None

    def select(x, start, count):
        if isinstance(x, Expr):
            return replace(x, args=tuple(select(a, start, count) for a in x.args))
        if not isinstance(x, Tensor):
            return x
        return x.view((x.shape[0], count, x.shape[2]), x.stride, start * x.stride[1])

    smaller = {}
    narrowed = set()
    for i in reversed(range(len(program.ops))):
        op = program.ops[i]
        y = op.out
        view = wanted.get(y.storage)
        if (view is not None and len(op.outputs) == 1 and len(y.shape) == len(view.shape) == 3
                and y.contiguous and y.offset == 0 and y.stride == view.stride
                and y.shape[::2] == view.shape[::2] and view.shape[1] < y.shape[1]
                and view.offset % y.shape[2] == 0):
            start, count = view.offset // y.shape[2], view.shape[1]
            expr = op.args[0] if op.kind == "map" else None
            local = (op.kind == "project" or (op.kind == "norm" and op.attrs["width"] == y.shape[2])
                     or (expr is not None and all(t.shape == y.shape for t in tensors(op.args))))
            if local and start + count <= y.shape[1]:
                if expr is not None:
                    args = (select(expr, start, count),)
                else:
                    args = (select(op.args[0], start, count), *op.args[1:])
                smaller[view] = Tensor.new(y.dtype, view.shape)
                op = replace(op, outputs=(smaller[view],), args=args)
                program.ops[i] = op
                narrowed.add(op)
        for arg in tensors(op.args):
            if len(arg.shape) != 3 or wanted.setdefault(arg.storage, arg) != arg:
                wanted[arg.storage] = None
    if not smaller:
        return

    def resolve(x):
        if isinstance(x, Expr):
            return replace(x, args=tuple(map(resolve, x.args)))
        return smaller.get(x, x) if isinstance(x, Tensor) else x

    new = []
    for op in program.ops:
        if op not in narrowed and not any(t in smaller for t in tensors(op.args)):
            new.append(op)
            continue
        args = tuple(map(resolve, op.args))
        if op in narrowed and op.kind != "map" and not args[0].contiguous:
            # A strided slice at the edge of the row-local region. Linear and
            # normalization kernels consume dense rows; maps take strides.
            packed = Tensor.new(args[0].dtype, args[0].shape)
            new.append(Op("copy", (packed,), (args[0],)))
            args = (packed, *args[1:])
        new.append(replace(op, args=args))
    program.ops = new


def _pass(program, phase, packable):
    uses = Counter(t.storage for op in program.ops for t in tensors(op.args))
    uses.update(t.storage for t in program.outputs)
    uses.update(t.storage for op in program.ops for t in op.mutations)
    producer, dead, new = {}, set(), []
    unread_norms = {}
    for op in program.ops:
        if phase == "canonical":
            op = quantize(op, producer, uses, dead)
            if (op.kind == "fp8_linear" and type(op.out.size) is int
                    and op.out.size // op.out.shape[-1] > 128 and min(op.args[1].shape) >= 512):
                # Reusing the decoded matrix beats unpacking the same packet
                # in every wave of a large prefill. Do not cache live weights.
                x, packed, scales, _, _ = op.args
                weight = Tensor.new(x.dtype, packed.shape)
                new.append(Op("fp8_unpack", (weight,), (packed, scales), op.attrs))
                op = Op("gemm", op.outputs, (x, weight))
            if op.kind == "map" and op.args[0].kind == "mul":
                op = _rms_chain(op, producer, uses, dead)
            elif op.kind == "matmul":
                op = _manual_attention(op, producer, uses, dead)
            elif op.kind == "map" and op.args[0].kind == "cast":
                op = _promoted_attention(op, producer, uses, dead)
            if op.kind == "attention":
                op = _grouped_attention(op, producer, uses, dead)
        elif phase == "patterns":
            original_args = op.args
            # Select the BLAS tile after narrowing, but before grouping
            # projections or absorbing SiLU into a small-row kernel.
            # A tiled matrix can cross over sooner. Keep small gate/up pairs
            # in one skinny kernel rather than adding an activation launch.
            if (op.kind == "project" and op.args[2] is None
                    and op.out.dtype in (torch.float16, torch.bfloat16)
                    and type(op.out.size) is int and min(op.args[1].shape) >= 128
                    and ((rows := op.out.size // op.out.shape[-1]) >= 64
                         or (rows > 16 and op.out.shape[-1] >= 32768)
                         or (rows >= 16 and op.args[1].shape[1] >= 4096 and op.out.shape[-1] >= 2048)
                         or (rows >= 16 and op.args[1] in packable and op.args[1].size >= 4 << 20))):
                op = Op("gemm", op.outputs, op.args[:2])
            elif op.kind == "matmul":
                op = _routed(op, producer, uses, dead)
            elif op.kind == "attention":
                op = _paged_attention(op, producer, uses, dead)
            elif op.kind == "copy":
                op = _attention_layout(op, producer, uses, dead)
            elif op.kind == "cat":
                op = _norm_cat(op, unread_norms, uses, dead)
                if op.kind == "cat":
                    op = _rotate(op, producer, uses, dead)
            elif op.kind == "norm":
                op = _residual_norm(op, new[-1] if new else None, uses, dead)
            elif op.kind == "map":
                op = _gate(op, producer, uses, dead)
            # Delay norms until cat only while no intervening op reads them.
            if op.mutates:
                unread_norms.clear()
            else:
                for t in tensors(original_args):
                    unread_norms.pop(t.storage, None)
                if op.kind == "norm":
                    unread_norms[op.out.storage] = op
        elif phase == "epilogue" and op.kind == "map":
            op = _epilogue(op, producer, uses, dead)
        elif phase == "rotary" and op.kind in ("map", "cat"):
            op = _norm_rope(op, producer, uses, dead)
        elif phase == "maps" and op.kind == "map":
            expr, = op.args
            args = []
            for x in expr.args:
                src = producer.get(x.storage) if isinstance(x, Tensor) else None
                if (src and src.kind == "map" and uses[x.storage] == 1 and x == src.out
                        and expr.kind != "rotate_half"):
                    dead.add(src)
                    x = src.args[0]
                args.append(x)
            op = replace(op, args=(replace(expr, args=tuple(args)),))
        new.append(op)
        # Do not move a read across a cache write, even through another view.
        if op.mutates:
            producer.clear()
        else:
            for t in op.outputs:
                producer[t.storage] = op
    program.ops = [op for op in new if op not in dead]


def _cache_range(op, producer):
    """Recognize arange(K) <= pos[:,None], optionally intersected with a window."""
    def source(x, kind):
        src = producer.get(x.storage) if isinstance(x, Tensor) else None
        return src if src is not None and src.kind == kind and src.out == x else None

    if op.out.dtype != torch.bool or len(op.out.shape) != 2:
        return None
    high, low = op, None
    if op.args[0].kind in ('and_', 'bitwise_and', 'logical_and'):
        high, low = (source(t, 'map') for t in op.args[0].args)
        if not (high and low and low.args[0].kind == 'gt'):
            return None
    if high.args[0].kind != 'le':
        return None
    columns, pos = high.args[0].args
    seq = source(columns, 'arange')
    if not (seq and type(seq.attrs['start']) is int and seq.attrs['start'] == 0
            and seq.attrs['step'] == 1 and columns.dtype == torch.int64
            and isinstance(pos, Tensor) and pos.dtype == torch.int64
            and pos.shape == (op.out.shape[0], 1) and columns.shape == (op.out.shape[1],)):
        return None
    if not low:
        return high, pos, 0, (seq, high)
    lhs, lower = low.args[0].args
    offset = source(lower, 'map')
    if lhs != columns or not offset or offset.args[0].kind != 'sub':
        return None
    x, window = offset.args[0].args
    if x != pos or type(window) is not int or not 0 < window < 2**31:
        return None
    return high, pos, window, (seq, high, offset, low, op)


def _live_attention(program):
    # Build range descriptions while all mask operands are still in scope.
    # Snapshot the cursor where the original comparison read it; K/V writes
    # and even an in-place advance of the cursor can follow before attention.
    if not any(op.kind == 'arange' for op in program.ops):
        return
    producer, ranges, snapshots, discard = {}, {}, {}, set()
    for op in program.ops:
        if op.mutates:
            producer.clear()
            for t in op.mutations:
                ranges.pop(t.storage, None)
        elif op.kind in ('arange', 'map'):
            if op.kind == 'map' and (bounds := _cache_range(op, producer)):
                ranges[op.out.storage] = (op.out, bounds)
            producer[op.out.storage] = op
        elif op.kind == 'attention' and len(op.args) == 5 and not op.attrs['causal']:
            q, k, v, mask, sink = op.args
            if mask is None or mask.storage not in ranges:
                continue
            original, (high, pos, window, chain) = ranges[mask.storage]
            b, _, rows, d = q.shape
            # Transformers presents a [T,S] causal mask to SDPA as [1,1,T,S].
            # Only singleton leading axes may differ; another view of the same
            # storage can describe a different set of valid positions.
            if (mask.shape[:-2] not in ((), (1,), (1, 1)) or mask.shape[-2:] != original.shape
                    or mask.offset != original.offset or mask.stride[-2:] != original.stride
                    or q.dtype not in (torch.float16, torch.bfloat16)
                    or not all(type(n) is int for n in (b, rows, d, k.shape[2], v.shape[3]))
                    or d % 64 or v.shape[3] % 32
                    or original.shape != (rows, k.shape[2])):
                continue
            if high not in snapshots:
                cursor = Tensor.new(pos.dtype, pos.shape)
                snapshots[high] = Op('copy', (cursor,), (pos,))
            op.args = (q, k, v, snapshots[high].out, sink)
            op.attrs['window'] = window
            discard.update(chain)
    if not snapshots:
        return
    live = {t.storage for t in program.outputs}
    kept = []
    for op in reversed(program.ops):
        if op not in discard or op.out.storage in live:
            kept.append(op)
            live.update(t.storage for t in tensors(op.args))
            live.update(t.storage for t in op.mutations)
        if op in snapshots:
            kept.append(snapshots[op])
            live.add(snapshots[op].args[0].storage)
    program.ops = kept[::-1]


def _group_projections(ops):
    def linear(op):
        return (op.kind == "project" and op.attrs["act"] == "Linear"
                and op.args[5] is None and op.args[6] is None)

    # Q/K projections may be separated by pure maps (e.g. rotary). Hoist
    # across those maps only if the later weights and biases were ready.
    grouped, candidate, written = [], None, set()
    for op in ops:
        if linear(op):
            if candidate is not None:
                prev = grouped[candidate]
                if (op.args[0] == prev.args[0] and len(prev.outputs) < 4
                        and sum(y.shape[-1] for y in (*prev.outputs, op.out)) < 2**31
                        and not any(arg.storage in written for arg in tensors(op.args[1:3]))):
                    grouped[candidate] = replace(prev, outputs=(*prev.outputs, op.out),
                                                 args=(*prev.args, *op.args[1:3]))
                    written.add(op.out.storage)
                    continue
            candidate = len(grouped)
            written = {op.out.storage}
        elif op.kind == "map" and candidate is not None:
            written.add(op.out.storage)
        else:
            candidate = None
        grouped.append(op)
    return grouped


# Index generation, position arithmetic and short mask construction can
# cost more launches than the decoder itself. A single block can run a
# bounded chain in program order, keeping intermediates in shared memory.
_SMALL = {"arange", "cat", "stack", "map", "lookup", "copy", "pad", "gather",
          "repeat_interleave", "matmul", "cumsum", "add_", "copy_", "index_copy_"}


def _tile_bytes(op):
    if op.kind not in _SMALL or any(type(n) is not int for n in op.out.shape):
        return 0
    if type(op.work_items) is not int or op.work_items > 1024 or not op.out.contiguous:
        return 0
    if op.kind == "matmul":
        k = op.args[0].shape[-1]
        if type(k) is not int or k > 4:
            return 0
    if op.kind == "cumsum" and op.out.size // op.out.shape[-1] > 4:
        return 0
    return op.work_items * op.out.dtype.itemsize


def _tiles(program):
    uses = Counter(t.storage for op in program.ops for t in tensors(op.args))
    uses.update(t.storage for t in program.outputs)
    uses.update(t.storage for op in program.ops for t in op.mutations)
    result, run = [], []

    def flush():
        if len(run) < 2:
            result.extend(run)
        else:
            # The workspace planner only sees live-in and live-out storage.
            made = {op.out.storage for op in run}
            reads = [t for op in run for t in tensors(op.args)]
            local = Counter(t.storage for t in reads)
            args = tuple({t.storage: t for t in reads if t.storage not in made}.values())
            # Writes are live even when nothing consumes the result. Keep a
            # single base pointer for all reads and writes to each storage.
            outputs = tuple({op.out.storage: op.out for op in run
                             if uses[op.out.storage] > local[op.out.storage]}.values())
            result.append(Op("tile", outputs or run[-1].outputs, args, dict(steps=tuple(run))))
        run.clear()

    size = params = 0
    for op in program.ops:
        n = _tile_bytes(op)
        count = 1 + sum(1 for _ in tensors(op.args)) if n else 0
        if not n or size + n > 16384 or params + count > 128 or len(run) == 32:
            flush()
            size = params = 0
        if n:
            run.append(op)
            size += n
            params += count
        else:
            result.append(op)
    flush()
    return result


def fuse(program, inputs, weight_cache, *, compare):
    from .regions import discover
    packable = parameter_slots(program, inputs) if weight_cache is not None else {}
    for phase in ("canonical", "patterns", "epilogue", "maps", "rotary"):
        _pass(program, phase, packable)
        if phase == "canonical":
            _narrow_rows(program)
        elif phase == "patterns":
            _live_attention(program)
    program.ops = boundaries(program)
    packed = pack_projections(program, inputs, packable, weight_cache) if packable else None
    program.ops = _group_projections(program.ops)
    fixed = replace(program, ops=_tiles(program)) if compare else None
    discover(program)
    program.ops = _tiles(program)
    return packed, fixed
