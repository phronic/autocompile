"""Generate a small search space from scalar programs and their physical strides."""

from __future__ import annotations

import math
from dataclasses import replace

from . import regions
from .ir import Expr, require
from .shapes import dimension


def _traffic(t, axis):
    # Rank candidate inner axes by bytes touched by adjacent lanes, capped at
    # one cache line per lane. Repeated broadcast reads share a cache line.
    if -axis > len(t.shape) or type(t.shape[axis]) is int and t.shape[axis] == 1:
        return 0
    stride = t.stride[axis]
    return min(64, stride * t.dtype.itemsize) if type(stride) is int else t.dtype.itemsize


def _arithmetic(expr):
    if not isinstance(expr, Expr):
        return 0
    cost = 8 if expr.kind in ('exp', 'pow', 'sin', 'cos', 'tanh', 'log', 'gelu', 'tanh_gelu', 'silu') else 1
    return cost + sum(map(_arithmetic, expr.args))


def _point(op, inputs, body, size, packed):
    shape = op.out.shape
    buffers = (*op.outputs, *inputs)
    cost = {a: sum(_traffic(t, a) for t in buffers) for a in range(-len(shape), 0)}
    normal = max(1, cost.get(-1, op.out.dtype.itemsize))
    # An operand packet already covers consecutive columns. Otherwise search
    # both ordinary logical order and the cheapest physical inner axis.
    inner = (a for a in cost if type(shape[a]) is not int or shape[a] > 1)
    axis = -1 if packed else min(inner, key=cost.get, default=-1)
    permute = 'i'
    options = [
        ('256x1 linear', 'point', '256,1,false,false', str(normal)),
        ('128x1 linear', 'point', '128,1,false,false', str(normal)),
        ('128x2 blocked', 'point', '128,2,true,false', str(normal)),
        ('64x4 striped', 'point', '64,4,false,false', str(normal)),
        ('256x4 striped', 'point', '256,4,false,false', str(normal)),
    ]
    if axis != -1 and cost[axis] <= normal:
        n, tail = dimension(shape[axis]), dimension(math.prod(shape[axis+1:]))
        permute = f'i / ({n} * {tail}) * ({n} * {tail}) + i % {n} * {tail} + (i / {n}) % {tail}'
        for threads, items in ((128, 1), (256, 2)):
            options.append((f'{threads}x{items} axis {axis}', 'point',
                            f'{threads},{items},false,true', str(max(1, cost[axis]))))
    methods = f'''__device__ int64_t size() const {{ return {dimension(size)}; }}
    __device__ int64_t permute(int64_t i) const {{ return {permute}; }}
    __device__ void apply(int64_t i) const {{ {body} }}'''
    return methods, options


def _fold(op):
    if op.kind == 'fold':
        red = next(s for s in op.attrs['steps'] if s.kind in ('sum', 'mean'))
    else:
        red = op
        op = replace(op, attrs=dict(steps=(red,), width=red.args[0].shape[red.attrs['axis']]))
    x, = red.args
    axis = red.attrs['axis'] - len(x.shape)
    width = op.attrs['width']
    k = dimension(width)
    element, epilogue = regions.fold_body(op)
    methods = f'''__device__ int64_t size() const {{ return {dimension(op.out.size)}; }}
    __device__ int64_t width() const {{ return {k}; }}
    __device__ void add(int64_t i, int64_t j, float& acc) const {{ {element} }}
    __device__ void finish(int64_t i, float acc) const {{ {epilogue} }}'''
    along = max(1, _traffic(x, axis))
    across = max(1, _traffic(x, -2 if axis == -1 else -1))
    lanes = 64 if type(width) is not int or width <= 256 else 256
    if type(width) is int and width <= 16:
        lanes = 1
    # The first choice is also the capture / autotune-disabled schedule.
    options = []
    for threads, group, column in dict.fromkeys(((256 if lanes == 1 else lanes, lanes, False),
                                                 (256, 1, False), (256, 16, False), (64, 64, False),
                                                 (256, 256, False), (256, 8, True), (256, 32, True))):
        if type(width) is int and width > 4096 and group == 1:
            continue
        layout = 'column LDS' if column else 'row'
        traffic = across if column or group == 1 else along
        options.append((f'{threads//group}x{group} {layout}', 'fold',
                        f'{threads},{group},{str(column).lower()}', f'{k}, {traffic}'))
    return methods, options, width


def _matrix(op, scalar):
    from .codegen import _index

    x, w = op.args
    batch = op.out.shape[:-2]
    m, n = map(dimension, op.out.shape[-2:])
    k = dimension(x.shape[-1])

    def read(t, name, i, j):
        strides = t.broadcast((*batch, *t.shape[-2:]))[:-2]
        base = _index(batch, strides, 'b')
        return f'float({name}[{base} + {i} * {dimension(t.stride[-2])} + {j} * {dimension(t.stride[-1])}])'

    methods = f'''using Element = {op.out.ctype};
    __device__ int64_t size() const {{ return {dimension(op.out.size)}; }}
    __device__ int64_t m() const {{ return {m}; }}
    __device__ int64_t n() const {{ return {n}; }}
    __device__ int64_t k() const {{ return {k}; }}
    __device__ int64_t permute(int64_t i) const {{ return i; }}
    __device__ void apply(int64_t i) const {{ {scalar} }}
    __device__ float left(int64_t b, int64_t r, int64_t j) const {{ return {read(x, 'x0', 'r', 'j')}; }}
    __device__ float right(int64_t b, int64_t j, int64_t c) const {{ return {read(w, 'x1', 'j', 'c')}; }}
    __device__ void store(int64_t i, float value) const {{ y[i] = Element(value); }}'''
    a = _traffic(x, -2) < _traffic(x, -1)
    b = _traffic(w, -2) < _traffic(w, -1)
    options = [('256x1 scalar dots', 'point', '256,1,false,false', f'double({k}) * {2*x.dtype.itemsize}')]
    for tm, tn, tk, ta, tb in ((16, 16, 16, a, b), (16, 32, 8, a, b), (32, 32, 16, a, b),
                               (8, 64, 16, a, b), (32, 16, 8, not a, not b)):
        load = ('T' if ta else 'N') + ('T' if tb else 'N')
        traffic = f'{max(1, _traffic(x, -2 if ta else -1))}, {max(1, _traffic(w, -2 if tb else -1))}'
        options.append((f'{tm}x{tn}x{tk} LDS {load}', 'matrix',
                        f'{tm},{tn},{tk},{str(ta).lower()},{str(tb).lower()}', f'{m}, {n}, {k}, {traffic}'))
    return methods, options, dimension(math.prod(batch)), f'2.0 * {k}'


def emit(emitter, op, inputs, *, packed=False):
    """Lower a pure region to one functor shared by a family of HIP kernels."""
    from .codegen import _body, _map

    kind = op.kind
    size = op.out.size // (2 if packed else 1)
    n = dimension(size)
    work = size
    arithmetic = str(1 + sum(_arithmetic(s.args[0]) for s in op.attrs.get('steps', (op,)) if s.kind == 'map'))
    if kind in ('sum', 'mean', 'fold'):
        methods, options, width = _fold(op)
        work *= width
        require(size < 2**31, 'reduction grid too large')
    else:
        require((size + 255) // 256 < 2**31, 'kernel grid too large')
        if kind == 'matmul':
            methods, options, batch, arithmetic = _matrix(op, _body(op, inputs))
            work *= op.args[0].shape[-1]
        else:
            if kind == 'region':
                body = regions.body(op)
            elif packed:
                body = _map(op.args[0], op.out, inputs, packed=True)
            else:
                body = _body(op, inputs)
            methods, options = _point(op, inputs, body, size, packed)

    multi = kind in ('region', 'fold', 'sum', 'mean')
    params = [f'{t.ctype}* y{j if multi else ""};' for j, t in enumerate(op.outputs)]
    params.extend(f'const {t.ctype}* x{j};' for j, t in enumerate(inputs))
    args = [emitter.ptr(t) for t in (*op.outputs, *inputs)]
    if 'dims.v[' in methods:
        params.append('Dims dims;')
        args.append('dims')
    definition = '\n    '.join([*params, methods])
    name = emitter.functors.setdefault(definition, f'Work{len(emitter.functors)}')
    label = f'{kind}[{len(op.attrs["steps"])}]' if 'steps' in op.attrs else kind
    emitter.headers.update(('tuning', 'reductions', 'search'))
    if not emitter.autotune or (type(work) is int and work < 4096):
        options = options[:1]
    variants = []
    for _, family, params, extra in options:
        extent = batch if family == 'matrix' else n
        variants.append(f'search::{family}<{name},{params}>({extent}, {extra})')
    space = f'search::Space<{len(options)}>' + '{{' + ', '.join(variants) + '}}'
    slot = 'nullptr'
    if len(options) > 1:
        geometry = 'x'.join(str(d) if type(d) is int else '?' for d in op.out.shape) or 'scalar'
        slot = emitter.choices('search/' + label, op.out.ctype, geometry, tuple(o[0] for o in options), name)
    emitter.call(label, 'search::choose', name + '{' + ', '.join(args) + '}', space, arithmetic,
                 slot, work if type(work) is not int else 0, returns_error=True)
