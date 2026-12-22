"""Lower Dynamo's high-level graph before attention and linear are decomposed."""

from __future__ import annotations

import math
import operator

import torch
import torch.nn.functional as F
from torch.fx import Node, map_arg

from .aiter import lower_aiter
from .collectives import lower_collective
from .ir import FLOATS, FP8, Expr, Program, Tensor, Unsupported, require, tensors
from .quant_fusion import packed_linear
from .quantized import mxfp4_linear

_VIEWS = {
    "view", "reshape", "flatten", "unflatten", "squeeze", "unsqueeze", "expand",
    "expand_as", "transpose", "permute", "t", "movedim", "swapaxes", "swapdims",
    "select", "narrow", "split", "split_with_sizes", "chunk", "unbind", "detach",
    "contiguous", "clone", "view_as", "reshape_as", "__getitem__", "getitem",
}
_UNARY = {
    "relu", "silu", "gelu", "sigmoid", "tanh", "neg", "abs", "sin", "cos", "exp",
    "log", "sqrt", "rsqrt", "square", "reciprocal", "logical_not",
}
_BINARY = {
    "add", "sub", "mul", "div", "truediv", "pow", "gt", "ge", "lt", "le", "eq",
    "ne", "and_", "or_", "logical_and", "logical_or", "bitwise_and", "bitwise_or",
}
_CASTS = {"to", "float", "half", "bfloat16", "int", "long", "bool", "type_as"}


def _name(node):
    if node.op == "call_method":
        if node.target in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
            return node.target[2:-2]
        return node.target
    require(node.op == "call_function", f"unsupported FX node {node.op}")
    fn = node.target
    require(getattr(fn, "__module__", None) in {
        "torch", "torch._C", "torch._C._nn", "torch.nn.functional", "_operator",
        "builtins", "torch.amp.autocast_mode", "torch.autograd.grad_mode",
    }, f"custom function {fn}")
    return fn.__name__


def _meta(node):
    return node.meta.get("example_value")


def _tensor(meta, device):
    require(isinstance(meta, torch.Tensor), "expected tensor metadata")
    require(meta.device == device and meta.layout == torch.strided, "mixed device or sparse tensor")
    require(not meta.is_conj() and not meta.is_neg(), "lazy conjugate or negative tensor")
    return Tensor.new(meta.dtype, meta.shape, meta.stride())


def _view(p, x, src, dst, device):
    y = _tensor(dst, device)
    require(x.dtype == y.dtype, "reinterpret-cast view")
    if torch._C._is_alias_of(src, dst):
        return x.view(y.shape, y.stride, dst.storage_offset() - src.storage_offset())
    # reshape/flatten may have to materialize a noncontiguous input.
    require(x.size == y.size, "non-view indexing")
    return p.emit("copy", y, x)


def _axis(dim, rank):
    require(isinstance(dim, int) and -rank <= dim < rank, "expected one static axis")
    return dim % rank


def _rows(x, width):
    require(x.contiguous and x.dtype in FLOATS, "requires dense floating point rows")
    require(x.size // width < 2**31 and 0 < width < 2**31, "row kernel grid too large")


def _same_type(out, *args):
    require(all(a is None or a.dtype == out.dtype for a in args), "mixed precision operation")


def _attention(p, out, q, k, v, mask, dropout, causal, scale, gqa):
    require(not dropout and out.dtype in FLOATS, "attention requires floating point and no dropout")
    _same_type(out, q, k, v)
    require(len(q.shape) == len(k.shape) == len(v.shape) == 4, "expected [B,H,T,D] attention")
    b, h, t, d = q.shape
    bk, hk, s, dk = k.shape
    dv = v.shape[-1]
    require(b == bk and d == dk and v.shape[:3] == (b, hk, s), "broadcast attention batches")
    require(h == hk or (gqa and h % hk == 0), "unsupported grouped query heads")
    require(max(d, dv) <= 256 and max(b, h) <= 65535, "unsupported attention geometry")
    require(out.shape == (b, h, t, dv), "attention output layout")
    if mask is not None:
        require(mask.dtype in (torch.bool, torch.float32, q.dtype), "attention mask precision")
        mask.broadcast((b, h, t, s))
    require(scale is None or isinstance(scale, (float, int)), "dynamic attention scale")
    return p.emit("attention", out, q, k, v, mask, None, causal=causal, manual=False,
                  scale=1.0 / math.sqrt(int(d)) if scale is None else scale)


def _lower_node(p, node, env, device, pending):
    meta = _meta(node)
    if node.op == "placeholder":
        if isinstance(meta, torch.SymInt):
            p.symbols[len(p.inputs) + len(p.symbols)] = meta
            return meta
        x = _tensor(meta, device)
        p.inputs.append(x)
        return x
    args = map_arg(node.args, env.__getitem__)
    kw = map_arg(node.kwargs, env.__getitem__)
    # An empty allocation can be elided only if its first use initializes
    # the entire buffer. Never let an uninitialized view or read escape.
    fresh = {env[n] for n in node.all_input_nodes if n in pending} if pending else ()
    if node.op == "call_function":
        converted = lower_aiter(p, node, args, kw, fresh)
        if converted is not NotImplemented:
            if fresh:
                pending.difference_update(node.all_input_nodes)
            return converted
    require(not fresh, "read of uninitialized allocation")
    if node.op == "output":
        require(isinstance(args[0], (tuple, list)), "non-flat Dynamo graph result")
        p.outputs = tuple(args[0])
        require(all(isinstance(o, Tensor) for o in p.outputs), "non-tensor graph output")
        return None

    def arg(index, key, default=None):
        return args[index] if len(args) > index else kw.get(key, default)

    if node.target is torch._C._log_api_usage_once and type(args[0]) is str:
        # This idempotent host marker has no tensor dependencies.
        return torch._C._log_api_usage_once(args[0])
    if node.target is mxfp4_linear:
        return packed_linear(p, _tensor(meta, device), arg(0, "x"), arg(1, "weight"),
                             arg(2, "scale"), arg(3, "indices"))
    reduced = lower_collective(p, node, args, kw, device)
    if reduced is not None:
        return reduced
    name = _name(node)
    x = arg(0, "input")
    require(kw.get("out") is None and not kw.get("inplace"), "out= or inplace operation")
    if name in ("_set_grad_enabled", "_exit_autocast"):
        require(name != "_set_grad_enabled" or not x, "inner gradient context")
        return None
    if name == "_enter_autocast":
        require(arg(2, "enabled") is False, "inner autocast context")
        return None
    if node.target is operator.getitem and isinstance(x, (list, tuple)):
        return x[args[1]]
    if name in ("size", "stride") and isinstance(x, Tensor):
        layout = x.shape if name == "size" else x.stride
        dim = arg(1, "dim")
        return layout if dim is None else layout[dim]
    if name == "numel" and isinstance(x, Tensor):
        return x.size
    if isinstance(meta, torch.SymInt):
        require(name in ("storage_offset", "sym_sum", "add", "sub", "mul", "floordiv", "mod"),
                "non-layout symbol")
        return meta
    if node.target is getattr and isinstance(x, tuple) and args[1] in ("values", "indices"):
        return x[args[1] == "indices"]
    if name in _VIEWS or (node.target is getattr and args[1] in ("T", "mT")):
        require(isinstance(x, Tensor), "non-tensor view")
        if name in ("getitem", "__getitem__"):
            idx = args[1]
            indices = idx if isinstance(idx, tuple) else (idx,)
            if indices and all(isinstance(i, Tensor) for i in indices):
                require(all(i.dtype in (torch.int32, torch.int64) and i.shape for i in indices),
                        "boolean or scalar indexing")
                return p.emit("lookup", _tensor(meta, device), x, *indices, wrap=True)
            require(all(type(i) in (int, slice) or i is None or i is Ellipsis for i in indices),
                    "advanced multidimensional indexing")
        src_node = node.args[0] if node.args else node.kwargs["input"]
        require(isinstance(src_node, Node), "non-tensor view source")
        src = _meta(src_node)
        if isinstance(meta, (tuple, list)):
            return tuple(_view(p, x, src, item, device) for item in meta)
        return _view(p, x, src, meta, device)
    # FP8 storage is byte-addressed, but not integer-valued. Until it has
    # been decoded, only metadata/view operations and casts are legal.
    if any(t.dtype in FP8 for t in tensors((*args, *kw.values()))):
        require(name in _CASTS and isinstance(x, Tensor) and x.dtype in FP8
                and meta.dtype in FLOATS, "unsupported FP8 arithmetic")
    if name == "topk":
        k = arg(1, "k")
        require(1 <= k <= 32 and arg(3, "largest", True) and arg(4, "sorted", True),
                "requires sorted largest top-k with k <= 32")
        require(_axis(arg(2, "dim", -1), len(x.shape)) == len(x.shape) - 1, "non-last top-k")
        out = tuple(_tensor(m, device) for m in meta)
        x = p.dense(x)
        _rows(x, x.shape[-1])
        return p.emit("topk", out, x, k=int(k))

    # torch.cat accepts an empty 1-D tensor as the initial state of a growing
    # cache. It contributes no elements and needs no device allocation.
    if (name in ("tensor", "empty", "new_empty") and isinstance(meta, torch.Tensor)
            and tuple(meta.shape) == (0,) and all(
                user.target in (torch.cat, torch.concat, torch.concatenate) for user in node.users
            )):
        return None

    out = _tensor(meta, device)
    require(out.dtype not in FP8, "unsupported FP8 encoding")
    if name in ("empty", "empty_like", "new_empty"):
        pending.add(node)
        return out

    def pointwise(op, *values):
        for a in values:
            if isinstance(a, Tensor):
                a.broadcast(out.shape)
            else:
                require(type(a) in (bool, float, int) or isinstance(a, torch.SymInt),
                        "non-numeric pointwise argument")
        return p.emit("map", out, Expr(op, values, out.dtype))

    if name == "linear":
        w, bias = arg(1, "weight"), arg(2, "bias")
        require(len(w.shape) == 2 and x.shape[-1] == w.shape[1], "linear weight geometry")
        _same_type(out, x, w, bias)
        _rows(out, w.shape[0])
        require(bias is None or bias.shape == (w.shape[0],), "linear bias geometry")
        return p.emit("project", out, p.dense(x), p.dense(w), p.dense(bias), None, None,
                      None, None, act="Linear", experts=0, repeat=1)
    if name == "embedding":
        w = arg(1, "weight")
        if node.target is torch.embedding:
            w, x = arg(0, "weight"), arg(1, "indices")
        else:
            require(arg(3, "max_norm") is None, "embedding with in-place renormalization")
        require(x.dtype in (torch.int32, torch.int64) and len(w.shape) == 2, "embedding geometry")
        return p.emit("lookup", out, w, x, wrap=False)
    if name in ("rms_norm", "layer_norm"):
        rms = name == "rms_norm"
        norm_shape = tuple(arg(1, "normalized_shape"))
        weight = arg(2, "weight")
        bias = None if rms else arg(3, "bias")
        eps = arg(3 if rms else 4, "eps", None if rms else 1e-5)
        if eps is None:
            eps = torch.finfo(torch.float32).eps
        width = math.prod(norm_shape)
        require(norm_shape and x.shape[-len(norm_shape):] == norm_shape, "norm dimensions")
        _same_type(out, x, weight, bias)
        _rows(out, width)
        return p.emit("norm", out, p.dense(x), None, p.dense(weight), p.dense(bias),
                      rms=rms, width=width, eps=eps)
    if name == "scaled_dot_product_attention":
        return _attention(p, out, arg(0, "query"), arg(1, "key"), arg(2, "value"),
                          arg(3, "attn_mask"), arg(4, "dropout_p", 0.),
                          arg(5, "is_causal", False), kw.get("scale"), kw.get("enable_gqa", False))
    if name in ("bmm", "matmul", "mm"):
        y = arg(1, "mat2" if name != "matmul" else "other")
        _same_type(out, x, y)
        require(out.dtype in FLOATS and min(len(x.shape), len(y.shape)) >= 2, "matrix geometry")
        require(out.contiguous, "non-contiguous matrix result")
        if len(y.shape) == 2 and y.stride == (1, y.shape[0]) and x.contiguous:
            _rows(out, y.shape[1])
            w = y.view(y.shape[::-1], y.stride[::-1])
            return p.emit("project", out, x, w, None, None, None, None, None,
                          act="Linear", experts=0, repeat=1)
        return p.emit("matmul", out, x, y)
    if name == "softmax":
        require(_axis(arg(1, "dim"), len(x.shape)) == len(x.shape) - 1, "non-last softmax")
        _rows(out, x.shape[-1])
        if out.dtype != x.dtype:
            x = p.emit("map", Tensor.new(out.dtype, x.shape), Expr("cast", (x,), out.dtype))
        return p.emit("softmax", out, p.dense(x))
    if name == "diff":
        require(arg(1, "n", 1) == 1, "higher-order difference")
        axis = _axis(arg(2, "dim", -1), len(x.shape))
        parts = tuple(t for t in (kw.get("prepend"), x, kw.get("append")) if t is not None)
        _same_type(out, *parts)
        if len(parts) > 1:
            shape = list(out.shape)
            shape[axis] += 1
            x = p.emit("cat", Tensor.new(out.dtype, shape), *parts, axis=axis)
        return pointwise("ne" if x.dtype == torch.bool else "sub",
                         x.view(out.shape, x.stride, x.stride[axis]), x.view(out.shape, x.stride))
    if name == "cumsum":
        require(_axis(arg(1, "dim"), len(x.shape)) == len(x.shape) - 1 and out.contiguous
                and out.dtype == torch.int64 and x.dtype in (torch.bool, torch.int32, torch.int64),
                "requires a last-axis integer prefix sum")
        require(out.size // out.shape[-1] < 2**31, "scan grid too large")
        return p.emit(name, out, p.dense(x))
    if name in ("sum", "mean", "argmax"):
        dim = arg(1, "dim")
        if isinstance(dim, (list, tuple)) and len(dim) == 1:
            dim = dim[0]
        if dim is None:
            x = p.dense(x)
            x = x.view((x.size,), (1,))
            dim = 0
        axis = _axis(dim, len(x.shape))
        require(x.dtype in FLOATS and (out.dtype in FLOATS or name == "argmax"), "integer reduction")
        require(out.contiguous and out.size < 2**31, "reduction output layout")
        if name == "argmax":
            require(axis == len(x.shape) - 1, "non-last argmax")
            p.emit("topk", (Tensor.new(x.dtype, out.shape), out), p.dense(x), k=1)
            return out
        return p.emit(name, out, x, axis=axis)
    if name in ("cat", "concat", "concatenate", "stack"):
        xs = [t for t in arg(0, "tensors") if t is not None]
        axis = _axis(arg(1, "dim", 0), len(out.shape))
        _same_type(out, *xs)
        require(1 <= len(xs) <= 64, "empty or large concatenation")
        if len(xs) == 1:
            return p.emit("copy", out, xs[0])
        return p.emit("stack" if name == "stack" else "cat", out, *xs, axis=axis)
    if name == "pad":
        pad = arg(1, "pad")
        value = arg(3, "value")
        require(arg(2, "mode", "constant") == "constant" and len(pad) <= 2 * len(x.shape)
                and all(type(n) is int for n in pad), "requires constant padding")
        left = (0,) * (len(x.shape) - len(pad) // 2) + tuple(reversed(pad[::2]))
        return p.emit("pad", out, x, left=left, value=0 if value is None else value)
    if name == "repeat_interleave":
        count = arg(1, "repeats")
        require(isinstance(count, int) and count > 0, "dynamic repeat count")
        axis = _axis(arg(2, "dim"), len(x.shape))
        return p.emit(name, out, x, count=count, axis=axis)
    if name == "gather":
        axis = _axis(arg(1, "dim"), len(x.shape))
        idx = arg(2, "index")
        require(idx.dtype == torch.int64, "gather indices")
        return p.emit(name, out, x, idx, axis=axis)
    if name in ("index_copy_", "copy_", "add_"):
        require(x.contiguous and not torch.are_deterministic_algorithms_enabled(),
                "requires a contiguous, non-deterministic write destination")
        if name == "index_copy_":
            axis = _axis(arg(1, "dim"), len(x.shape))
            idx, src = arg(2, "index"), arg(3, "source")
            require(idx.dtype == torch.int64 and len(idx.shape) == 1 and x.dtype == src.dtype
                    and src.shape == x.shape[:axis] + idx.shape + x.shape[axis + 1:]
                    and src.storage is not x.storage, "unsupported indexed write")
            return p.emit(name, x, idx, src, axis=axis)
        y = arg(1, "src" if name == "copy_" else "other")
        if isinstance(y, Tensor):
            require(y.storage is not x.storage, "aliasing in-place operands")
            y.broadcast(x.shape)
        else:
            require(name == "add_" and isinstance(y, (float, int, torch.SymInt)), "unsupported in-place operand")
        require(kw.get("alpha", 1) == 1, "scaled in-place addition")
        return p.emit(name, x, y)
    if name in _CASTS:
        if x.dtype == out.dtype and not kw.get("copy", False) and x.stride == out.stride:
            return x
        return pointwise("cast", x)
    if name in ("invert", "bitwise_not") and x.dtype == torch.bool:
        return pointwise("logical_not", x)
    if name in _UNARY:
        require(x.dtype in FLOATS or name == "logical_not", "non-floating unary operation")
        if name in ("relu", "silu"):
            require(not arg(1, "inplace", False), "in-place activation")
        if name == "gelu" and kw.get("approximate") == "tanh":
            name = "tanh_gelu"
        return pointwise(name, x)
    if name in _BINARY:
        require(kw.get("alpha", 1) == 1 and kw.get("rounding_mode") is None, "scaled or rounded arithmetic")
        return pointwise(name, x, arg(1, "exponent" if name == "pow" else "other"))
    if name == "where":
        if node.op == "call_method":
            return pointwise(name, arg(1, "condition"), x, arg(2, "other"))
        return pointwise(name, arg(0, "condition"), arg(1, "input"), arg(2, "other"))
    if name == "masked_fill":
        return pointwise("where", arg(1, "mask"), arg(2, "value"), x)
    if name == "clamp":
        lo, hi = arg(1, "min"), arg(2, "max")
        require(lo is not None and hi is not None, "one-sided clamp")
        return pointwise(name, x, lo, hi)
    if name == "dropout":
        require(node.target is F.dropout and (not arg(2, "training", True) or arg(1, "p", 0.5) == 0),
                "training dropout")
        return x
    if name == "arange":
        start = args[0] if len(args) >= 2 else kw.get("start", 0)
        step = arg(2, "step", 1)
        require(isinstance(start, (int, torch.SymInt)) and type(step) is int and out.dtype in (torch.int64, torch.int32),
                "requires integer arange")
        return p.emit(name, out, start=start, step=step)
    if name in ("zeros", "ones", "full", "zeros_like", "ones_like", "full_like", "new_zeros", "new_ones"):
        fill = arg(1, "fill_value") if name.startswith("full") else int("ones" in name)
        return pointwise("cast", fill)
    raise Unsupported(f"no HIP lowering for {node.target}")


def lower(graph, device):
    p = Program()
    env = {}
    pending = set()
    for node in graph.graph.nodes:
        try:
            env[node] = _lower_node(p, node, env, device, pending)
        except Unsupported as exc:
            raise Unsupported(f"{node.name}: {exc}") from exc
    require(p.ops, "no HIP work in graph")
    return p
