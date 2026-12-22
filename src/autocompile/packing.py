"""Pack immutable parameter matrices once for gfx942 hipBLASLt inference."""

from collections import defaultdict
from dataclasses import dataclass, replace

import torch

from .ir import Expr, Op, Tensor, tensors


@dataclass
class PackedInputs:
    values: tuple
    guards: tuple
    pending: tuple

    def bind(self, inputs):
        for i, w, version in self.guards:
            if inputs[i] is not w or (version is not None and w._version != version):
                raise RuntimeError("pack_weights=True requires fixed parameters; recompile after changing weights")
        # A second specialization or concurrent invocation can use a stream
        # other than the one that enqueued the copies, even without autotune.
        if self.pending:
            pending = tuple(event for event in self.pending if not event.query())
            for event in pending:
                event.wait()
            self.pending = pending
        return self.values


def _pack(weights):
    # COL16_4R8: one 16-by-32 tile per wave, eight consecutive BF16s/lane.
    # Copy each branch straight into its final position, without a dense cat.
    k = weights[0].shape[1]
    n = sum(w.shape[0] for w in weights)
    packed = weights[0].new_empty((n // 16, k // 32, 4, 16, 8))
    start = 0
    for w in weights:
        tiles = w.shape[0] // 16
        packed[start:start + tiles].copy_(w.view(tiles, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4))
        start += tiles
    return packed.view(n, k)


def _combine(group, consumer):
    # A column slice of the combined GEMM has a longer row pitch. Only fold
    # private results consumed by stride-aware maps or rotary cache writes.
    width = sum(op.out.shape[-1] for op in group)
    if width >= 2**31:
        return None
    first = group[0].out
    out = Tensor.new(first.dtype, (*first.shape[:-1], width))
    offsets = {}
    start = 0
    for op in group:
        offsets[op.out.storage] = (start, op.out.shape[-1])
        start += op.out.shape[-1]
    views = {}
    for t in tensors(consumer.args):
        if t.storage not in offsets:
            continue
        base, n = offsets[t.storage]
        # Every axis advances either within a single row or by whole rows.
        row, col = divmod(t.offset, n)
        if (any(s >= n and s % n for s in t.stride)
                or col + sum((d - 1) * s for d, s in zip(t.shape, t.stride) if s < n) >= n):
            return None
        strides = tuple(s if s < n else s // n * width for s in t.stride)
        views[t] = out.view(t.shape, strides, row * width + base + col)

    def resolve(x):
        if isinstance(x, Expr):
            return replace(x, args=tuple(map(resolve, x.args)))
        return views.get(x, x) if isinstance(x, Tensor) else x

    consumer.args = tuple(map(resolve, consumer.args))
    return out


def parameter_slots(program, inputs):
    """Only full, read-only matrices are eligible for the tiled BLAS layout."""
    written = {t.storage for op in program.ops for t in op.mutations}
    return {t: i for i, t in enumerate(program.inputs)
            if isinstance(inputs[i], torch.nn.Parameter) and t.storage not in written
            and t.dtype == torch.bfloat16 and len(t.shape) == 2 and t.contiguous
            and min(t.shape) >= 128 and t.shape[0] % 16 == 0 and t.shape[1] % 32 == 0}


def pack_projections(program, inputs, sources, cache):
    """Bind additional read-only inputs, leaving real parameter storage alone."""
    readers = defaultdict(set)
    observed = {x.storage for x in program.outputs}
    for op in program.ops:
        for arg in tensors(op.args):
            readers[arg.storage].add(op)
        observed.update(t.storage for t in op.mutations)

    def eligible(op):
        return (op.kind == 'gemm' and op.args[1] in sources and op.out.contiguous
                and 16 <= op.out.size // op.args[1].shape[0] < 2**31)

    def private_consumer(op):
        uses = readers[op.out.storage]
        if op.out.storage not in observed and len(uses) == 1:
            consumer, = uses
            if consumer.kind in ('map', 'rope_cache'):
                return consumer

    new, bound, slots, guarded = [], [], {}, {}
    pending, created = set(), {}
    i = 0
    while i < len(program.ops):
        first = program.ops[i]
        i += 1
        if not eligible(first):
            new.append(first)
            continue
        x = first.args[0]
        y = first.out
        group = [first]
        consumer = private_consumer(first)
        if consumer is not None:
            for j in range(i, min(len(program.ops), i + 3)):
                other = program.ops[j]
                if not (eligible(other) and other.args[0] == x and private_consumer(other) is consumer):
                    break
                group.append(other)
            if len(group) > 1:
                combined = _combine(group, consumer)
                if combined is None:
                    group = [first]
                else:
                    y = combined
                    i += len(group) - 1
        weights = tuple(op.args[1] for op in group)
        if weights not in slots:
            indices = tuple(sources[w] for w in weights)
            params = tuple(inputs[j] for j in indices)
            versions = tuple(None if w.is_inference() else w._version for w in params)
            key = params, versions
            if key in cache:
                value, ready = cache[key]
                pending.add(ready)
            else:
                with torch.no_grad():
                    value = created[key] = _pack(params)
            for j, w, version in zip(indices, params, versions):
                guarded[j] = (j, w, version)
            slots[weights] = Tensor.new(value.dtype, value.shape)
            program.inputs.append(slots[weights])
            bound.append(value)
        new.append(Op('packed_gemm', (y,), (x, slots[weights], *weights)))
    program.ops = new
    if created:
        ready = torch.cuda.current_stream().record_event()
        cache.update((key, (value, ready)) for key, value in created.items())
        pending.add(ready)
    return PackedInputs(tuple(bound), tuple(guarded.values()), tuple(pending)) if bound else None
