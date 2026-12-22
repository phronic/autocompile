"""Contract bounded pointwise DAGs and single-reduction DAGs on storage dependencies."""

from collections import Counter

from .ir import Expr, Op, contiguous_strides, tensors
from .shapes import dimension


# Bound both the compiler's local search and the size of a generated kernel.
_WINDOW = 32
_MAX_STEPS = 16
_MAX_PARAMS = 24
_MAX_SCALARS = 80
_REDUCTIONS = ('sum', 'mean')


def _cost(expr):
    if not isinstance(expr, Expr):
        return 0
    if expr.kind == 'rotate_half':  # reads a different lane of its input
        return _MAX_SCALARS + 1
    return 1 + sum(map(_cost, expr.args))


def _disjoint(t, *, dense=False):
    if t.contiguous:
        return True
    span = 1
    for s, n in sorted(zip(t.stride, t.shape), key=lambda item: item[0]):
        if n != 1:
            if s < span or (dense and s != span):
                return False
            span += (n - 1) * s
    return True


def _bijection(x, y):
    # Exactly one thread must visit each producer element if its result is live.
    return (x == y or (x.offset == y.offset and x.size == y.size
                        and _disjoint(x, dense=True) and _disjoint(y, dense=True)))


def _candidate(steps, uses, costs):
    if len(steps) > _MAX_STEPS or sum(costs[s] for s in steps) > _MAX_SCALARS:
        return None
    reductions = [s for s in steps if s.kind in _REDUCTIONS]
    if len(reductions) > 1:
        return None
    red = reductions[0] if reductions else None
    made = {s.out.storage: s.out for s in steps}
    # Prefix consists of exactly the maps needed to compute one contribution.
    # They use one logical lane per j; epilogue values use one lane per row.
    prefix = set()
    if red:
        needed = {red.args[0].storage}
        for s in reversed(steps[:steps.index(red)]):
            if s.out.storage in needed:
                prefix.add(s)
                needed.update(t.storage for t in tensors(s.args))
    pre = tuple(s for s in steps if s in prefix)
    post = tuple(s for s in steps if s not in prefix and s is not red)
    external, internal = {}, Counter()
    for s in steps:
        for t in tensors(s.args):
            y = made.get(t.storage)
            if y is None:
                external[t] = None
                continue
            if s is not red and t != y:
                # Loading another view via a register is not a pointwise edge.
                return None
            internal[t.storage] += 1
    for group, domain in ((pre, pre[-1].out if pre else None),
                          (post, red.out if red else steps[0].out)):
        if any(s.out.shape != domain.shape for s in group):
            return None
    if pre:
        private = {s.out.storage for s in pre}
        if any(t.storage in private for s in post for t in tensors(s.args)):
            return None
    # A live read through *any* view requires storing the original result. Put
    # a row-domain output first, since its size drives the reduction launch.
    row = ((red,) if red else ()) + post
    outputs = tuple(s.out for s in row if uses[s.out.storage] > internal[s.out.storage])
    if not outputs:
        return None
    live_pre = tuple(s.out for s in pre if uses[s.out.storage] > internal[s.out.storage])
    if pre:
        x, y = red.args[0], pre[-1].out
        if not _bijection(x, y):
            # A private producer can shrink to the reduction's slice. A live
            # one cannot: the untouched elements still need to be written.
            end = x.offset + 1 + sum((n - 1) * s for n, s in zip(x.shape, x.stride))
            if (live_pre or not _disjoint(y, dense=True) or not _disjoint(x)
                    or x.offset < y.offset or end > y.offset + y.size):
                return None
    outputs += live_pre
    if len(outputs) + len(external) > _MAX_PARAMS:
        return None
    attrs = dict(steps=pre + row)
    if red:
        attrs['width'] = red.args[0].shape[red.attrs['axis']]
    return Op('fold' if red else 'region', outputs, tuple(external), attrs)


def _contract(ops, uses, costs):
    """Move pure units together only if their legal insertion intervals overlap."""
    def reads(op):
        return {t.storage for t in tensors(op.args)}

    def writes(op):
        return {t.storage for t in op.outputs}

    loads = [reads(op) for op in ops]
    stores = [writes(op) for op in ops]
    while len(ops) > 1:
        best = None
        for a, lhs in enumerate(ops):
            last = len(ops)  # latest position of lhs: before first intervening reader
            for b in range(a + 1, len(ops)):
                rhs = ops[b]
                edge = stores[a] & loads[b]
                sibling = loads[a] & loads[b]
                # Prefer eliminating a producer/consumer edge to horizontal
                # fusion, especially over a change in iteration domain.
                score = (bool(edge), b == a + 1)
                if (edge or sibling) and (best is None or score > best[0]):
                    slot = min(b, last)
                    if not any(st & loads[b] for st in stores[slot:b]):
                        steps = lhs.attrs.get('steps', (lhs,)) + rhs.attrs.get('steps', (rhs,))
                        op = _candidate(steps, uses, costs)
                        if op is not None:
                            best = (score, a, b, slot, op)
                if edge:
                    last = min(last, b)
                if best and best[0] == (True, True):
                    break
            if best and best[0] == (True, True):
                break
        if best is None:
            break
        _, a, b, slot, op = best
        # Indices before deleting lhs. Insert at the latest valid position.
        for items, item in ((ops, op), (loads, reads(op)), (stores, writes(op))):
            del items[b]
            items.insert(slot, item)
            del items[a]
    return ops


def discover(program):
    from .fusion import _tile_bytes

    uses = Counter(t.storage for op in program.ops for t in tensors(op.args))
    uses.update(t.storage for t in program.outputs)
    uses.update(t.storage for op in program.ops for t in op.mutations)
    # Native map/reduction results normally own fresh storage. Do not treat
    # an aliased destination or one written by two pure ops as a new SSA name.
    writers = Counter(t.storage for op in program.ops if not op.mutates for t in op.outputs)
    writers.update(t.storage for t in program.inputs)
    tileable = [False, *(bool(_tile_bytes(op)) for op in program.ops), False]
    run, result, costs = [], [], {}
    for i, op in enumerate(program.ops):
        tiny_chain = tileable[i + 1] and (tileable[i] or tileable[i + 2])
        cost = _cost(op.args[0]) if op.kind == 'map' else 1
        eligible = (op.kind in ('map', *_REDUCTIONS) and len(op.outputs) == 1
                    and writers[op.out.storage] == 1 and not tiny_chain
                    and cost <= _MAX_SCALARS and _disjoint(op.out))
        if not eligible or len(run) == _WINDOW:
            result.extend(_contract(run, uses, costs))
            run = []
        if eligible:
            costs[op] = cost
            run.append(op)
        else:
            result.append(op)
    result.extend(_contract(run, uses, costs))
    program.ops = result


class _Scalars:
    """One logical lane: retain typed SSA locals, materializing only live stores."""

    def __init__(self, op, index):
        self.inputs = {t: f'x{k}' for k, t in enumerate(op.args)}
        self.outputs = {t: f'y{k}' for k, t in enumerate(op.outputs)}
        self.values = {}
        self.index = index
        self.lines = []

    def define(self, t, value, temporaries=()):
        from .codegen import _cast, _index

        name = f'r{len(self.values)}'
        self.lines.extend([f'{t.ctype} {name};', '{', *temporaries,
                           f'{name} = {_cast(t.dtype, value)};', '}'])
        self.values[t] = name
        if t in self.outputs:
            self.lines.append(f'{self.outputs[t]}[{_index(t.shape, t.stride, self.index)}] = {name};')

    def emit(self, step):
        from .codegen import _expression, _index, _read

        def load(t):
            value = self.values.get(t)
            if value is None:
                idx = _index(step.out.shape, t.broadcast(step.out.shape), self.index)
                value = f'{self.inputs[t]}[{idx}]'
            return _read(t.dtype, value)

        lines, value = _expression(step.args[0], load)
        self.define(step.out, value, lines)


def body(op):
    lane = _Scalars(op, 'i')
    for step in op.attrs['steps']:
        lane.emit(step)
    return '\n'.join(lane.lines)


def fold_body(op):
    from .codegen import _index, _read, _reduced_value

    steps = op.attrs['steps']
    k = next(k for k, s in enumerate(steps) if s.kind in _REDUCTIONS)
    red = steps[k]
    x, = red.args
    axis = red.attrs['axis']
    shape = x.shape[:axis] + x.shape[axis + 1:]

    def offset(strides):
        base = _index(shape, strides[:axis] + strides[axis + 1:])
        return f'({base}) + j * {dimension(strides[axis])}'

    lane = _Scalars(op, 'q')
    if k:
        y = steps[k-1].out
        if x == y:
            index = offset(contiguous_strides(x.shape))
        else:
            # Convert the reduction view's physical offset back to its dense
            # producer's logical index. Handles reshape and axis permutations.
            delta = dimension(x.offset - y.offset)
            lane.lines.append(f'const int64_t addr = {delta} + {offset(x.stride)};')
            index = 'addr' if y.contiguous else ' + '.join(
                f'((addr / {dimension(s)}) % {dimension(n)}) * {dimension(c)}'
                for s, n, c in zip(y.stride, y.shape, contiguous_strides(y.shape)) if n != 1) or '0'
        lane.lines.append(f'const int64_t q = {index};')
        for s in steps[:k]:
            lane.emit(s)
        value = lane.values[y]
    else:
        value = f'{lane.inputs[x]}[{offset(x.stride)}]'
    lane.lines.append(f'acc += float({_read(x.dtype, value)});')

    row = _Scalars(op, 'i')
    row.define(red.out, _reduced_value(red))
    for s in steps[k+1:]:
        row.emit(s)
    return '\n'.join(lane.lines), '\n'.join(row.lines)
