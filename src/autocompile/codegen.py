"""Generate one HIP translation unit and one stream-ordered host launch plan."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch

from .collectives import RCCL_TYPES
from .ir import FLOATS, FP8, TYPES, Expr, Tensor, Unsupported, contiguous_strides, require, tensors
from .shapes import dimension

# Separate measured schedules for every supported skinny batch, plus prefill.
TUNING_SLOTS = 65


@lru_cache(None)
def _header(name):
    return (Path(__file__).parent / "kernels" / f"{name}.hip").read_text()


def _literal(value):
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, (int, torch.SymInt)):
        return dimension(value)
    if type(value) is float:
        if math.isnan(value):
            return "NAN"
        if math.isinf(value):
            return "INFINITY" if value > 0 else "-INFINITY"
        return value.hex() + "f"
    raise Unsupported("expected a static scalar")


def _coord(shape, axis, i="i"):
    scale = math.prod(shape[axis + 1:])
    return f"(({i} / {dimension(scale)}) % {dimension(shape[axis])})"


def _index(shape, strides, i="i", replace=None):
    if not replace and strides == contiguous_strides(shape):
        return i
    terms = []
    for axis, stride in enumerate(strides):
        if not stride:
            continue
        if replace and axis in replace:
            coord = replace[axis]
        elif shape[axis] == 1:
            continue
        else:
            coord = _coord(shape, axis, i)
        terms.append(f"({coord}) * {dimension(stride)}")
    return " + ".join(terms) or "0"


def _strides(strides):
    return "Stride4{" + ", ".join(map(dimension, strides)) + "}"


def _cast(dtype, value):
    if dtype in (torch.float16, torch.bfloat16):
        value = f"float({value})"
    return f"{TYPES[dtype]}({value})"


def _read(dtype, value):
    if dtype in FP8:
        return f"fp8_value<{_literal(dtype == torch.float8_e4m3fnuz)}>({value})"
    return f"float({value})" if dtype in FLOATS else value


_EXPRS = {
    "cast": "{0}", "relu": "({0} < 0.f ? 0.f : {0})", "silu": "{0} / (1.f + expf(-{0}))",
    "gelu": "0.5f * {0} * (1.f + erff(0.7071067811865475f * {0}))",
    "tanh_gelu": "0.5f * {0} * (1.f + tanhf(0.7978845608028654f * ({0} + 0.044715f * {0} * {0} * {0})))",
    "sigmoid": "1.f / (1.f + expf(-{0}))", "tanh": "tanhf({0})", "neg": "-({0})",
    "abs": "fabsf({0})", "sin": "sinf({0})", "cos": "cosf({0})", "exp": "expf({0})",
    "log": "logf({0})", "sqrt": "sqrtf({0})", "rsqrt": "rsqrtf({0})", "square": "{0} * {0}",
    "reciprocal": "1.f / {0}", "logical_not": "!{0}", "pow": "powf({0}, {1})",
    "add": "{0} + {1}", "sub": "{0} - {1}", "mul": "{0} * {1}",
    "truediv": "float({0}) / float({1})", "div": "float({0}) / float({1})",
    "gt": "{0} > {1}", "ge": "{0} >= {1}", "lt": "{0} < {1}", "le": "{0} <= {1}",
    "eq": "{0} == {1}", "ne": "{0} != {1}", "and_": "{0} & {1}", "or_": "{0} | {1}",
    "logical_and": "{0} && {1}", "logical_or": "{0} || {1}",
    "bitwise_and": "{0} & {1}", "bitwise_or": "{0} | {1}",
    "where": "{0} ? {1} : {2}", "clamp": "{0} < {1} ? {1} : ({0} > {2} ? {2} : {0})",
    "fmin": "fminf({0}, {1})", "fmax": "fmaxf({0}, {1})",
    "fast_silu": "fast_silu({0})", "activation_bf16": "activation_bf16({0})",
}


def _packet_map(op, inputs):
    # Pair 16-bit operands in a 32-bit lane without cutting occupancy on
    # activation-heavy maps. Nonlocal expressions and broadcasts use indexing.
    def local(expr):
        return not isinstance(expr, Expr) or (expr.kind != "rotate_half" and all(map(local, expr.args)))

    out = op.out
    return (type(out.size) is int and out.size >= 65536 and out.size % 2 == 0
            and out.dtype in (torch.float16, torch.bfloat16) and out.contiguous
            and 0 < len(inputs) <= 4 and local(op.args[0])
            and all(x.dtype == out.dtype and x.shape == out.shape
                    and (x.contiguous or (x.shape[-1] % 2 == 0 and x.stride[-1] == 1)) for x in inputs))


def _expression(expr, load, rotate=None):
    # Each intermediate is rounded to its PyTorch dtype, even when fully fused.
    lines = []

    def visit(arg):
        if isinstance(arg, Tensor):
            return load(arg)
        if not isinstance(arg, Expr):
            return f"({_literal(arg)})"
        if arg.kind == "rotate_half":
            result = rotate(*arg.args)
        else:
            result = _EXPRS[arg.kind].format(*(visit(x) for x in arg.args))
        name = f"v{len(lines)}"
        lines.append(f"const auto {name} = {_cast(arg.dtype, result)};")
        return _read(arg.dtype, name)

    return lines, visit(expr)


def _map(expr, out, inputs, packed=False):
    def load(x):
        if packed:
            return _read(x.dtype, f"p{inputs.index(x)}.x[j]")
        idx = _index(out.shape, x.broadcast(out.shape))
        return _read(x.dtype, f"x{inputs.index(x)}[{idx}]")

    def rotate(x):
        half = x.shape[-1] // 2
        col = f"(i % {dimension(x.shape[-1])})"
        offset = f"(({col} + {dimension(half)}) % {dimension(2 * half)})"
        idx = _index(out.shape, x.broadcast(out.shape), replace={len(out.shape) - 1: offset})
        return f"({col} < {dimension(half)} ? -1.f : 1.f) * float(x{inputs.index(x)}[{idx}])"

    lines, value = _expression(expr, load, rotate)
    if packed:
        loads = [f"const auto p{j} = load_packet<Packet>(x{j} + {_index(x.shape, x.stride, '(i*2)')});"
                 for j, x in enumerate(inputs)]
        return "\n    ".join([f"using Packet = LanePacket<{out.ctype}, 2>;", *loads, "Packet result;",
                              "#pragma unroll", "for (int j = 0; j < 2; ++j) {",
                              *(f"    {line}" for line in lines), f"    result.x[j] = {_cast(out.dtype, value)};",
                              "}", "store_packet(y + i*2, result);"])
    lines.append(f"y[{_index(out.shape, out.stride)}] = {_cast(out.dtype, value)};")
    return "\n    ".join(lines)


def _join(op):
    axis, shape = op.attrs["axis"], op.out.shape
    pos = _coord(shape, axis)
    offset, branches = 0, []
    for j, x in enumerate(op.args):
        if op.kind == "stack":
            stride = x.stride[:axis] + (0,) + x.stride[axis:]
            src = _index(shape, stride)
            offset += 1
        else:
            src = _index(shape, x.stride, replace={axis: f"{pos} - {dimension(offset)}"})
            offset += x.shape[axis]
        branches.append(f"if ({pos} < {dimension(offset)}) {{ y[{_index(shape, op.out.stride)}] = x{j}[{src}]; return; }}")
    return "\n    ".join(branches)


def _matmul(op):
    x, w = op.args
    batch = op.out.shape[:-2]
    m, n = op.out.shape[-2:]
    k = x.shape[-1]

    def base(t):
        strides = t.broadcast((*batch, *t.shape[-2:]))[:-2]
        return _index(batch, strides, f"(i / {dimension(m*n)})")

    return f"""const int64_t a = {base(x)} + ((i / {dimension(n)}) % {dimension(m)}) * {dimension(x.stride[-2])};
    const int64_t b = {base(w)} + (i % {dimension(n)}) * {dimension(w.stride[-1])};
    float acc = 0.f;
    for (int j = 0; j < {dimension(k)}; ++j)
        acc = fmaf(float(x0[a + j * {dimension(x.stride[-1])}]), float(x1[b + j * {dimension(w.stride[-2])}]), acc);
    y[i] = {op.out.ctype}(acc);"""


def _reduced_value(op):
    # ATen MeanOps multiplies by a rounded float32 ratio. Dividing the
    # accumulator by the width instead changes half-precision ties.
    if op.kind == "mean":
        return f"acc * (float({dimension(op.out.size)}) / float({dimension(op.args[0].size)}))"
    return "acc"


def _reduce(op, threads):
    x, = op.args
    axis = op.attrs["axis"]
    shape = x.shape[:axis] + x.shape[axis + 1:]
    strides = x.stride[:axis] + x.stride[axis + 1:]
    length = x.shape[axis]
    start = "threadIdx.x" if threads > 1 else "0"
    reduce = ""
    if threads > 1:
        reduce = "__shared__ float tmp[4]; acc = reduction_all<false>(acc, tmp); if (threadIdx.x) return;"
    result = _reduced_value(op)
    return f"""const int64_t base = {_index(shape, strides)};
    float acc = 0.f;
    for (int64_t j = {start}; j < {dimension(length)}; j += {threads}) acc += float(x0[base + j * {dimension(x.stride[axis])}]);
    {reduce}
    y[i] = {op.out.ctype}({result});"""


def _body(op, inputs):
    out, kind = op.out, op.kind
    dst = _index(out.shape, out.stride)
    if kind in ("map", "map_"):
        return _map(op.args[0], out, inputs)
    if kind in ("cat", "stack"):
        return _join(op)
    if kind == "matmul":
        return _matmul(op)
    if kind == "arange":
        return f"y[{dst}] = {_literal(op.attrs['start'])} + i * {_literal(op.attrs['step'])};"
    x = op.args[0]
    if kind == "copy":
        return f"y[{dst}] = x0[{_index(x.shape, x.stride)}];"
    if kind == "pad":
        tests, coords = [], {}
        for axis, left in enumerate(op.attrs["left"]):
            if left or x.shape[axis] != out.shape[axis]:
                coord = f"({_coord(out.shape, axis)} - {left}LL)"
                tests.append(f"({coord} >= 0 && {coord} < {dimension(x.shape[axis])})")
                coords[axis] = coord
        src = _index(out.shape, x.stride, replace=coords)
        fill = _cast(out.dtype, _literal(op.attrs["value"]))
        return f"y[{dst}] = {' && '.join(tests) or 'true'} ? x0[{src}] : {fill};"
    if kind in ("copy_", "add_"):
        if isinstance(x, Tensor):
            value = _read(x.dtype, f"x0[{_index(out.shape, x.broadcast(out.shape))}]")
        else:
            value = _literal(x)
        if kind == "add_":
            value = f"{_read(out.dtype, f'y[{dst}]')} + {value}"
        return f"y[{dst}] = {_cast(out.dtype, value)};"
    if kind == "lookup":
        indices = op.args[1:]
        rank = len(indices)
        width = math.prod(x.shape[rank:])
        batch = out.shape[:len(out.shape) - (len(x.shape) - rank)]
        wrap = _literal(op.attrs["wrap"])
        terms = [_index(x.shape[rank:], x.stride[rank:], f"(i % {dimension(width)})")]
        for j, idx in enumerate(indices):
            row = _index(batch, idx.broadcast(batch), f"(i / {dimension(width)})")
            pos = f"checked_index(x{j + 1}[{row}], {dimension(x.shape[j])}, {wrap})"
            terms.append(f"{pos} * {dimension(x.stride[j])}")
        return f"y[{dst}] = x0[{' + '.join(terms)}];"
    axis = op.attrs["axis"]
    if kind == "index_copy_":
        src = op.args[1]
        index = f"x0[{_coord(src.shape, axis)} * {dimension(x.stride[0])}]"
        dst = _index(src.shape, out.stride, replace={axis: "j"})
        return (f"const int64_t j = checked_index({index}, {dimension(out.shape[axis])}, false);\n"
                f"    y[{dst}] = x1[{_index(src.shape, src.stride)}];")
    if kind == "gather":
        idx = op.args[1]
        pos = f"checked_index(x1[{_index(idx.shape, idx.stride)}], {dimension(x.shape[axis])}, false)"
    elif kind == "repeat_interleave":
        pos = f"{_coord(out.shape, axis)} / {op.attrs['count']}"
    else:
        raise AssertionError(kind)
    src = _index(out.shape, x.stride, replace={axis: pos})
    return f"y[{dst}] = x0[{src}];"


class Emitter:
    def __init__(self, addresses, arch, autotune):
        self.addresses = addresses
        self.arch = arch
        self.autotune = autotune
        self.functors = {}
        self.tuning = {}
        self.groups = {}
        self.peer_name = None
        self.headers = {"common"}
        self.blas = False
        self.gemm_plans = {}
        self.gemm_workspace = 0
        self.definitions = {}
        self.launches = []
        self.kernels = []

    def ptr(self, t):
        if t is None:
            return "nullptr"
        base = self.addresses[t.storage]
        return f"({base} + {dimension(t.offset)})" if t.offset else base

    def call(self, label, fn, *args, returns_error=False):
        def render(a):
            if isinstance(a, str):
                return a
            if isinstance(a, Tensor) or a is None:
                return self.ptr(a)
            return _literal(a)

        args = ", ".join(render(a) for a in args)
        self.kernels.append(label)
        self.launches.append((f"{fn}({args}, stream)", returns_error))

    def choices(self, label, dtype, geometry, *flags):
        key = (label, dtype, geometry, flags)
        slot = self.tuning.setdefault(key, len(self.tuning))
        return f"choices ? choices[{slot}] : nullptr"

    def tile(self, op):
        buffers = [t.storage for t in (*op.outputs, *op.args)]
        params = [f"{TYPES[b.dtype]}* p{i}" for i, b in enumerate(buffers)]
        ptrs = [self.addresses[b] for b in buffers]
        names = {b: f"p{i}" for i, b in enumerate(buffers)}
        decls, steps = [], []
        threads = 64

        def ptr(t):
            base = names[t.storage]
            return f"({base} + {dimension(t.offset)})" if t.offset else base

        for step in op.attrs["steps"]:
            out = step.out
            if out.storage not in names:
                buf = names[out.storage] = f"s{len(decls)}"
                decls.append(f"__shared__ {out.ctype} {buf}[{out.size}];")
            if step.kind == "cumsum":
                self.headers.add("reductions")
                width = out.shape[-1]
                rows = out.size // width
                threads = max(threads, rows * 64)
                steps.append(f"if (threadIdx.x < {rows * 64}) prefix_sum_row("
                             f"{ptr(out)}, {ptr(step.args[0])}, {width}, threadIdx.x / 64);")
                continue
            if step.work_items > 128:
                threads = 256
            inputs = tuple(tensors(step.args))
            bindings = [f"auto* y = {ptr(out)};"]
            bindings.extend(f"const auto* x{j} = {ptr(t)};" for j, t in enumerate(inputs))
            # A join returns after selecting a branch. The return must leave
            # only this element, not the kernel or its subsequent barriers.
            steps.append(f"""for (int64_t i = threadIdx.x; i < {step.work_items}; i += blockDim.x) {{
        [&]() {{ {' '.join(bindings)}
            {_body(step, inputs)}
        }}();
    }}""")
        body = "\n    ".join(decls) + "\n    " + "\n    __syncthreads();\n    ".join(steps)
        if "dims.v[" in body:
            params.append("Dims dims")
            ptrs.append("dims")
        source = f"({', '.join(params)}) {{\n    {body}\n}}"
        name = self.definitions.setdefault(source, f"tile_{len(self.definitions)}")
        self.launches.append((f"{name}<<<1, {threads}, 0, stream>>>({', '.join(ptrs)})", False))
        self.kernels.append(f"tile[{len(steps)}]")

    def generated(self, op):
        out, kind = op.out, op.kind
        inputs = tuple(tensors(op.args))
        if kind in ("map", "map_"):
            inputs = tuple(dict.fromkeys(inputs))
        size = op.work_items
        packed = kind in ("map", "map_") and _packet_map(op, inputs)
        if kind in ("region", "fold") or (self.autotune and not op.mutates and (
                type(size) is not int or size >= 4096 or kind in ("sum", "mean", "matmul"))):
            from .scheduling import emit

            return emit(self, op, inputs, packed=packed)
        per_row = False
        threads = 256
        if packed:
            size //= 2
            body = _map(op.args[0], out, inputs, packed=True)
        elif kind in ("sum", "mean"):
            width = op.args[0].shape[op.attrs["axis"]]
            per_row = width > 16
            if per_row:
                self.headers.add("reductions")
                threads = 64 if width <= 256 else 256
            body = _reduce(op, threads if per_row else 1)
        else:
            body = _body(op, inputs)
        args = [f"{out.ctype}* y"] + [f"const {t.ctype}* x{j}" for j, t in enumerate(inputs)]
        if per_row:
            index = "const int64_t i = blockIdx.x;"
            blocks = size
        else:
            index = f"const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= {dimension(size)}) return;"
            blocks = (size + threads - 1) // threads
        require(blocks < 2**31, "kernel grid too large")
        ptrs = [self.ptr(t) for t in (out, *inputs)]
        if "dims.v[" in index or "dims.v[" in body:
            args.append("Dims dims")
            ptrs.append("dims")
        source = f"({', '.join(args)}) {{\n    {index}\n    {body}\n}}"
        name = self.definitions.setdefault(source, f"{kind}_{len(self.definitions)}")
        self.launches.append((f"{name}<<<{dimension(blocks)}, {threads}, 0, stream>>>({', '.join(ptrs)})", False))
        self.kernels.append(kind)

    def emit(self, op):
        y, a, kw, t = op.out, op.args, op.attrs, op.out.ctype
        if any(x.dtype in FP8 for x in tensors(a)):
            self.headers.update(("tuning", "projection", "skinny", "fp8"))
        if op.kind in ("all_reduce", "all_gather"):
            group = self.groups.setdefault(kw["group_name"], len(self.groups))
            if "peers" in kw:
                self.headers.update(("tuning", "projection", "skinny", "reductions", "peers"))
                self.peer_name = kw["group_name"]
                norm = 1 + int(kw.get("round_norm", False)) if "rms" in kw else 0
                residual, weight = a[-2:] if norm else (None, None)
                weighted = _literal(weight is not None)
                label = "peer_sum" + ("+residual+rmsnorm" if norm else "")
                if "moe" in kw:
                    self.headers.update(("mxfp4", "expert_peers"))
                    moe = kw["moe"]
                    fn = (f"expert_peer_sum<{kw['peers']}, {y.size}, {moe['inter']}, "
                          f"{moe['experts']}, {moe['top']}, {norm}, {weighted}>")
                    skip = op.outputs[1] if len(op.outputs) == 6 else None
                    self.call("mxfp4+moe+" + label, fn, "peers", y, skip, *a[:7], *op.outputs[-4:],
                              residual, weight, kw.get("eps", 0.), returns_error=True)
                else:
                    w = a[1] if kw.get("project") else None
                    k = int(w.shape[1]) if w is not None else 0
                    skip = op.outputs[1] if len(op.outputs) == 2 else None
                    fn = f"peer_sum<{kw['peers']}, {y.size}, {norm}, {k}, {weighted}>"
                    self.call(("project+" if k else "") + label, fn, "peers", y, skip, a[0], w,
                              residual, weight, kw.get("eps", 0.), returns_error=True)
            elif op.kind == "all_reduce":
                # A boolean SUM in c10d is a logical OR.
                mode = "ncclMax" if y.dtype == torch.bool else "ncclSum"
                self.call("all_reduce", "reduce", a[0], y, y.size, RCCL_TYPES[y.dtype], mode,
                          f"groups[{group}]", returns_error=True)
            else:
                self.call("all_gather", "gather", a[0], y, a[0].size, RCCL_TYPES[y.dtype],
                          f"groups[{group}]", returns_error=True)
        elif op.kind == "tile":
            self.tile(op)
        elif op.kind == "fp8_unpack":
            n, k = a[0].shape
            fnuz = _literal(a[0].dtype == torch.float8_e4m3fnuz)
            self.call("fp8_unpack", f"fp8_unpack<{k}, {n}, {kw['block']}, {fnuz}>", y, *a)
        elif op.kind == "fp8_linear":
            n, k = map(int, a[1].shape)
            fnuz = a[1].dtype == torch.float8_e4m3fnuz
            gate = a[3] is not None
            block = kw["block"]
            label = "fp8+swiglu" if gate else "fp8"
            options = self.choices(label, t, f"{k}x{n}", fnuz, block)
            vector = _literal(self.arch == "gfx942")
            fn = f"fp8_linear<{k}, {n}, {block}, 128, {_literal(fnuz)}, {_literal(gate)}, {vector}>"
            self.call(label, fn, y, *a, y.size // n, options, "PlainOutput{}", returns_error=True)
        elif op.kind == "qkv_cache":
            q, key, value = op.outputs
            x, w, scale, ids, cos, sin = a
            n, k = map(int, w.shape)
            fnuz = _literal(w.dtype == torch.float8_e4m3fnuz)
            heads, d = map(int, q.shape[1:])
            kv, dv = map(int, value.shape[1:])
            epilogue = (f"RotaryCache<{heads},{kv},{d},{dv},{int(kw['rotary'])}>"
                        + "{" + ", ".join(map(self.ptr, (key, value, ids, cos, sin)))
                        + f", {dimension(key.shape[0])}, {_literal(kw['factor'])}" + "}")
            vector = _literal(self.arch == "gfx942")
            fn = f"fp8_linear<{k}, {n}, {kw['block']}, 128, {fnuz}, false, {vector}>"
            options = self.choices("fp8+rope+kv", t, f"{k}x{n}", fnuz, kw["block"], heads, kv, d, dv)
            self.call("fp8+rope+kv", fn, q, x, w, scale, None, None, q.shape[0], options,
                      epilogue, returns_error=True)
        elif op.kind == "mxfp4_linear":
            self.headers.update(("tuning", "reductions", "mxfp4"))
            x, w, scale, ids = a
            e, n, half = map(int, w.shape)
            top = int(ids.shape[1])
            fn = f"mxfp4_linear<{2*half}, {n}, {e}, {top}, {_literal(len(x.shape) == 2)}>"
            self.call("mxfp4", fn, y, *a, x.shape[0], returns_error=True)
        elif op.kind == "mxfp4_moe":
            self.headers.update(("tuning", "reductions", "mxfp4"))
            params = tuple(map(int, (y.shape[-1], kw["inter"], kw["experts"], kw["top"])))
            hidden, inter, experts, top = params
            fn = "mxfp4_moe"
            if (self.arch == "gfx942" and (type(y.shape[0]) is not int or y.shape[0] > 1)
                    and hidden % 1024 == 0 and inter % 512 == 0 and experts > 3 * top):
                self.headers.update(("projection", "skinny", "grouped"))
                fn = "grouped_moe"
            norm = 1 + int(kw.get("round_norm", False)) if "rms" in kw else 0
            label = "mxfp4+moe" + ("+residual+rmsnorm" if norm else "")
            fn = f"{fn}<{', '.join(map(str, params))}, {norm}>"
            options = self.choices(label, t, "x".join(map(str, params)), norm)
            residual, weight = a[7:] if norm else (None, None)
            skip = op.outputs[1] if len(op.outputs) == 7 else None
            self.call(label, fn, y, *a[:7], *op.outputs[-5:], y.shape[0], residual, weight, skip,
                      kw.get("eps", 0.), options, returns_error=True)
        elif op.kind in ("gemm", "packed_gemm"):
            self.blas = True
            x, weight = a[:2]
            n, k = weight.shape
            m = y.size // n
            dtype = "HIP_R_16BF" if y.dtype == torch.bfloat16 else "HIP_R_16F"
            if (self.arch == "gfx942" and all(type(d) is int for d in (m, k, n))
                    and m >= 16 and not (n % 8 or k % 8)):
                self.headers.update(("tuning", "gemm"))
                packed = op.kind == "packed_gemm"
                raw = a[2:] if packed else (weight,)
                widths = tuple(w.shape[0] for w in raw)
                heads = ", ".join(f"{{{self.ptr(w)}, {w.shape[0]}}}" for w in raw)
                group = f"GemmGroup<{len(raw)}>" + "{{" + heads + "}}"
                label = f"gemm+packed[{len(raw)}]" if packed else "gemm"
                geometry = f"{m}x{k}x{n}"
                index = self.gemm_plans.setdefault((t, geometry, packed), len(self.gemm_plans))
                options = self.choices(label, t, geometry, widths)
                # Split-K is most useful when M is small. All launches execute
                # on one stream, so a single bounded buffer serves the plan.
                workspace = min(8 << 20, (m * n * 16 + 255) & ~255) if m <= 128 else 0
                self.gemm_workspace = max(self.gemm_workspace, workspace)
                self.call(label, "tuned_gemm", f"plans[{index}]", options, "gemm", "handle", dtype,
                          y, x, weight if packed else None, group, m, n, k, "workspace" if workspace else None,
                          workspace, returns_error=True)
                return
            m, n, k = map(dimension, (m, n, k))
            # Column-major BLAS sees Y.T = W @ X.T without packing either operand.
            self.kernels.append("gemm")
            self.launches.append((
                f"gemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, {n}, {m}, {k}, &alpha, "
                f"{self.ptr(weight)}, {dtype}, {k}, {self.ptr(x)}, {dtype}, {k}, &beta, "
                f"{self.ptr(y)}, {dtype}, {n}, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)", True))
        elif op.kind == "project":
            self.headers.add("projection")
            n, k = a[1].shape[-2:]
            act = kw["act"]
            label = "expert" if kw["experts"] else "project"
            if act != "Linear":
                label += "+" + act.lower()
            if a[5] is not None:
                label += "+residual"
            weights = (*a[1:3], *a[7:])
            widths, heads = [], []
            for dst, w, bias in zip(op.outputs, weights[::2], weights[1::2], strict=True):
                widths.append(str(int(w.shape[-2])))
                heads.append("{" + ", ".join(map(self.ptr, (dst, w, bias))) + "}")
            if len(heads) > 1:
                label += f"[{len(heads)}]"
            group = f"ProjectionGroup<{t}, {', '.join(widths)}>" + "{{" + ", ".join(heads) + "}}"
            k, rows = int(k), y.size // n
            m = rows if type(rows) is int else 0
            args = (group, a[0], *a[3:7], kw["experts"], kw["repeat"], rows)
            if (self.arch == "gfx942" and t in ("f16", "bf16") and 128 <= k < 2**30
                    and k % 8 == 0 and m <= 64):
                self.headers.update(("skinny", "tuning"))
                bias = tuple(b is not None for b in weights[1::2])
                choices = self.choices(label, t, f"{k}x{'+'.join(widths)}", bias, a[4] is not None)
                routed = _literal(bool(kw["experts"]))
                fn = f"tuned_project<{t}, Act::{act}, {k}, {m}, {routed}>"
                self.call(label, fn, *args, choices, returns_error=True)
            else:
                self.call(label, f"project<{t}, Act::{act}, {k}>", *args)
        elif op.kind == "attention":
            self.headers.update(("attention", "tuning"))
            q, k, v, mask, sink = a[:5]
            b, h, queries, d = q.shape
            slots = a[5] if len(a) > 5 else None
            if slots is None:
                _, kv, keys, dv = v.shape
                st, capacity, ks, vs = "void", 0, k.stride, v.stride
            else:
                capacity, kv, dv = v.shape
                st, keys = slots.ctype, slots.size // b
                ks, vs = ((0, x.stride[1], x.stride[0], x.stride[2]) for x in (k, v))
            ms = mask.broadcast((b, h, queries, keys)) if mask is not None else (0,) * 4
            ss = sink.stride if sink is not None else (0,) * 4
            mt = mask.ctype if mask is not None else "float"
            label = "attention+sink" if sink is not None else "attention"
            if slots is not None:
                label += "+paged"
            window = kw.get("window", -1)
            fixed = keys if type(keys) is int else 0
            # PyTorch's top-left causal boundary agrees with the implicit
            # bottom-right flash cursor only for square attention.
            if (kw["causal"] and mask is None and self.arch == "gfx942" and t in ("bf16", "f16")
                    and type(queries) is int and queries == fixed and queries > 64 and d == dv == 128
                    and q.stride[-1] == k.stride[-1] == v.stride[-1] == 1):
                window = 0
            if window >= 0:
                label += "+window" if window else "+prefix"
                if (self.arch == "gfx942" and (queries > 64 or (queries >= 16 and b * h * queries >= 2048))
                        and dv in (64, 128) and q.stride[-1] == k.stride[-1] == v.stride[-1] == 1):
                    self.headers.update(("projection", "prefill"))
                    manual = _literal(kw["manual"])
                    self.call(label + "+mfma", f"prefill_attention<{t}, {d}, {dv}, {window}, {manual}>",
                              y, q, k, v, mask, sink, *map(_strides, (y.stride, q.stride, k.stride, v.stride, ss)),
                              b, h, kv, queries, keys, kw["scale"])
                    return
                # Short queries stream 64-key tiles. Longer prompts use the
                # row kernel with one live key interval per query, not a mask.
                fixed = 64 if queries <= 16 else -1
            elif (kw["causal"] or (type(queries) is int and queries > 16)
                  or (fixed and not 32 <= fixed <= 256)):
                fixed = -1
            choices = "nullptr"
            if (fixed > 0 and t in ("bf16", "f16") and int(d) % 64 == 0 and int(dv) % 64 == 0
                    and self.arch == "gfx942"):
                geometry = f"{keys if window >= 0 else fixed} keys D={d}/{dv} B={b} H={h}/{kv}"
                choices = self.choices(label, t, geometry, mt, st, mask is not None, window, kw["manual"])
            def layout(strides):
                if fixed > 0 and all(type(s) is int for s in strides):
                    return "StaticStride4<" + ", ".join(map(dimension, strides)) + ">{}"
                return _strides(strides)

            group = h // kv if type(h) is int and type(kv) is int else 0
            fn = (f"attention<{t}, {mt}, {int(d)}, {int(dv)}, {_literal(kw['manual'])}, "
                  f"{st}, {fixed}, {group}, {window}>")
            self.call(label, fn, y, q, k, v, mask, sink, slots, capacity,
                      *map(layout, (y.stride, q.stride, ks, vs, ms, ss)),
                      b, h, kv, queries, keys, kw["scale"], kw["causal"], choices, returns_error=True)
        elif op.kind in ("rotary", "rotary_"):
            self.headers.add("rotary")
            q, k, pos, cos, sin, offsets = a
            qo, ko = op.outputs
            flags = ", ".join(_literal(kw[key]) for key in ("neox", "suffix", "round_mul"))
            self.call("rotary_qk", f"rotary_qk<{t}, {cos.ctype}, {pos.ctype}, {flags}>",
                      qo, ko, *a, pos.size, kw["head_size"], cos.shape[1], cos.shape[0],
                      cos.stride[0], q.shape[-1], k.shape[-1], q.stride[-2], k.stride[-2],
                      qo.stride[-2], ko.stride[-2])
        elif op.kind == "rope_cache":
            self.headers.add("rotary")
            q, keys, values = op.outputs
            b, heads, seq, d = q.shape
            kv, capacity = keys.shape[1:3]
            strides = (_strides(x.stride) for x in (q, *a[:3]))
            tables = (_strides(z.broadcast(q.shape)) for z in a[-2:])
            self.call("rope+kv", f"rope_cache<{t}, {d}, {heads}, {kv}>", q, keys, values, *a,
                      *strides, *tables, b, seq, capacity)
        elif op.kind == "norm_cache":
            self.headers.add("reductions")
            q, keys, values = op.outputs
            b, heads, _, d = q.shape
            _, kv, capacity, _ = keys.shape
            r = kw["rotary"]
            tables = (_strides(z.broadcast((b, 1, 1, r))) for z in a[-2:])
            rounding = _literal(kw.get("round_norm", False))
            self.call("rmsnorm+rope+kv", f"norm_cache<{t}, {d}, {r}, {rounding}>",
                      q, keys, values, *a, *tables, kw["eps"], b, heads, kv, capacity)
        elif op.kind == "norm_rope":
            self.headers.add("reductions")
            _, seq, heads, d = y.shape
            r = kw["rotary"]
            tables = (_strides(z.broadcast((*y.shape[:-1], r))) for z in a[2:])
            rounding = _literal(kw.get("round_norm", False))
            self.call("rmsnorm+rope", f"norm_rope<{t}, {d}, {r}, {rounding}>",
                      y, *a, *tables, kw["eps"], seq, heads, y.size // d)
        elif op.kind == "norm_cat":
            self.headers.add("reductions")
            branches, offset, copies = [], 0, iter(op.outputs[1:])
            for j, width in enumerate(kw["widths"]):
                copy = next(copies) if kw["keep"][j] else None
                fields = [self.ptr(a[2*j]), self.ptr(a[2*j+1]), self.ptr(copy),
                          f"int({dimension(width)})", f"int({dimension(offset)})",
                          _literal(kw["eps"][j]), _literal(kw["round_norm"][j])]
                branches.append("{" + ", ".join(fields) + "}")
                offset += width
            params = f"{t}, {len(branches)}"
            group = f"NormCatGroup<{params}>" + "{{" + ", ".join(branches) + "}}"
            self.call("rmsnorm+cat", f"normalize_cat<{params}>", y, group, y.size // offset, offset)
        elif op.kind in ("norm", "norm_", "affine_norm"):
            self.headers.add("reductions")
            width, rms = kw["width"], kw["rms"]
            residual = op.outputs[1] if len(op.outputs) > 1 else None
            name = ("residual+" if a[1] is not None else "") + ("rmsnorm" if rms else "layernorm")
            rows = y.size // width
            if (self.arch == "gfx942" and rms and t == "bf16" and type(width) is int
                    and width % 2048 == 0 and width <= 8192 and a[2] is not None and a[3] is None
                    and not kw.get("round_norm") and not kw.get("gemma")
                    and (a[1] is None or (kw.get("fp32_add") and residual is not None))):
                self.call(name, f"packet_rms<{width}, {_literal(a[1] is not None)}>",
                          y, residual, *a[:3], kw["eps"], rows)
                return
            rounding = _literal(kw.get("round_norm", False))
            fp32_add = _literal(kw.get("fp32_add", False))
            gemma = _literal(kw.get("gemma", False))
            self.call(name, f"normalize<{t}, {_literal(rms)}, {rounding}, {fp32_add}, {gemma}>",
                      y, residual, *a, kw["eps"], rows, width)
        elif op.kind == "cumsum":
            self.headers.add("reductions")
            width = y.shape[-1]
            self.call("cumsum", f"prefix_sum<{a[0].ctype}>", y, *a, y.size // width, width)
        elif op.kind in ("softmax", "topk"):
            self.headers.add("reductions")
            width = a[0].shape[-1]
            rows = a[0].size // width
            if len(op.outputs) == 3:
                self.call("top1+split", f"split_top1<{t}>", *op.outputs, *a, rows, width,
                          op.outputs[2].shape[-1], returns_error=True)
            else:
                fn = f"softmax<{t}>" if op.kind == "softmax" else f"topk<{t}, {kw['k']}>"
                self.call(op.kind, fn, *op.outputs, *a, rows, width)
        else:
            self.generated(op)

    def source(self, count):
        require(count <= 256, "too many independent dynamic size expressions")
        order = ("common", "tuning", "gemm", "projection", "skinny", "reductions", "rotary",
                 "attention", "prefill", "fp8", "mxfp4", "grouped", "peers", "expert_peers", "search")
        parts = [_header(name) for name in order if name in self.headers]
        communication = ""
        if self.groups:
            parts.insert(0, "#include <rccl/rccl.h>")
            communication = (", decltype(&ncclAllReduce) reduce, decltype(&ncclAllGather) gather,"
                             " ncclComm_t* groups, const void* peers")
        if self.blas:
            parts.insert(0, "#include <hipblas/hipblas.h>")
            communication += ", decltype(&hipblasGemmEx) gemm, hipblasHandle_t handle"
        if self.gemm_plans:
            parts.insert(0, "#include <new>\n#include <hipblaslt/hipblaslt.h>")
            communication += ", GemmPlan* plans"
        parts.append(f"struct Dims {{ int64_t v[{max(count, 1)}]; }};")
        parts.extend(f"struct {name} {{\n    {body}\n}};" for body, name in self.functors.items())
        parts.extend(f"__global__ void {name}{body}" for body, name in self.definitions.items())
        parts.append('extern "C" uint64_t autocompile_run(void** p, unsigned char* scratch, '
                     f'hipStream_t stream, const Dims* shape, int (*choices)[{TUNING_SLOTS}]' + communication + ') {')
        if count:
            parts.append("    const Dims& dims = *shape;")
        if self.gemm_workspace:
            parts.append(f"    void* workspace = scratch; scratch += {self.gemm_workspace};")
        if self.blas:
            parts.append("    constexpr float alpha = 1.f, beta = 0.f;")
        for i, (launch, returns_error) in enumerate(self.launches, 1):
            if not returns_error:
                parts.append(f"    {launch};")
                launch = "hipGetLastError()"
            parts.append(f"    if (auto err = {launch}) return ({i}ULL << 32) | unsigned(err);")
        parts.append("    return 0;\n}\n} // namespace autocompile\n")
        return "\n".join(parts)
