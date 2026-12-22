"""Lower graph-visible AITER contracts without importing or calling the vendor runtime."""

from __future__ import annotations

import operator
import sys
from functools import partial

import torch

from .ir import FLOATS, Expr, Tensor, Unsupported, require


# Match dispatcher identities, not Python wrapper names. In particular the
# routed RMSNorm and the low-level HIP binding have different write contracts.
_GATE = {
    "aiter::silu_and_mul": "fast_silu", "aiter::gelu_and_mul": "gelu",
    "aiter::gelu_tanh_and_mul": "tanh_gelu", "aiter::swiglu_and_mul": "swiglu",
    "aiter::gelu_fast": "tanh_gelu", "aiter::relu2": "relu2",
}
_NORM = {
    "aiter::rms_norm": "input weight epsilon",
    "aiter::rmsnorm2d_fwd": "input weight epsilon",
    "aiter_routed::rmsnorm": "input weight epsilon",
    "aiter::layer_norm": "input weight bias epsilon",
    "aiter::layernorm2d_fwd": "input weight bias epsilon",
    "aiter::rms_norm_cu": "out input weight epsilon",
    "aiter::rmsnorm": "out input weight epsilon",
    "aiter::fused_add_rms_norm_cu": "input residual_in weight epsilon",
    "aiter::rmsnorm2d_fwd_with_add": "out input residual_in residual_out weight epsilon",
    "aiter_routed::rmsnorm_with_add": "out input residual_in residual_out weight epsilon",
    "aiter::add_rmsnorm": "out input residual_in residual_out weight epsilon",
    "vllm_aiter::rms_norm": "x weight variance_epsilon",
    "vllm_aiter::fused_add_rms_norm": "x residual weight variance_epsilon",
}
_ROTARY = {
    "aiter::rotary_embedding_fwd", "aiter::batched_rotary_embedding",
    "vllm_aiter::rotary_embedding", "vllm::rocm_aiter_triton_rotary_embedding",
}
_FLASH = {"aiter::mha_fwd", "aiter::fmha_v3_fwd", "aiter::mha_fwd_native_splitkv"}


def specialize_hardware(ctx):
    # Dynamo unwraps lru_cache, which would trace rocminfo/subprocess in
    # AITER's Python flash dispatcher. Only these zero-argument, process-
    # cached device properties are constants. Scope hints to this trace.
    chip = sys.modules.get("aiter.jit.utils.chip_info")
    if chip is None:
        return
    tx = ctx._i_will_not_complain_if_bc_breaks_InstructionTranslator()
    for name in ("get_gfx_runtime", "get_gfx", "get_cu_num"):
        query = getattr(getattr(chip, name, None), "__wrapped__", None)
        if query is not None and not hasattr(query, "_dynamo_marked_constant"):
            torch.compiler.assume_constant_result(query)
            tx.output.add_cleanup_hook(partial(delattr, query, "_dynamo_marked_constant"))


def _fields(a, required, optional=""):
    keys = set(required.split())
    require(keys <= a.keys() <= keys.union(optional.split()), "unrecognized AITER schema")


def _result(meta, x, shape=None):
    shape = x.shape if shape is None else shape
    require(isinstance(meta, torch.Tensor) and meta.dtype == x.dtype and meta.is_contiguous()
            and tuple(meta.shape) == shape, "unexpected AITER result layout")
    return Tensor.new(x.dtype, shape, meta.stride())


def _activation_value(kind, args, dtype):
    # The activation module uses Opus' default narrowing, not the RMS
    # module's explicit round-to-nearest mode. Keep it when maps fuse.
    if dtype == torch.bfloat16:
        return Expr("activation_bf16", (Expr(kind, args, torch.float32),), dtype)
    return Expr(kind, args, dtype)


def _activation(p, name, a, fresh):
    _fields(a, "out input", "limit" if name == "aiter::silu_and_mul" else "")
    x, out = a["input"], a["out"]
    require(out.dtype in FLOATS and (x.dtype == torch.float32 or x.dtype == out.dtype)
            and x.contiguous and out.contiguous and x.shape and x.storage is not out.storage,
            "AITER activation layout or alias")
    kind = _GATE[name]
    if name in ("aiter::relu2", "aiter::gelu_fast"):
        require(x.shape == out.shape and x.dtype == out.dtype and x.dtype != torch.float32,
                "AITER unary activation layout")
        if kind == "relu2":
            expr = _activation_value("square", (Expr("fmax", (x, 0.), torch.float32),), x.dtype)
        else:
            expr = _activation_value(kind, (x,), x.dtype)
    else:
        require(x.shape[-1] % 2 == 0 and out.shape == (*x.shape[:-1], x.shape[-1] // 2),
                "AITER gate/up geometry")
        gate = x.view(out.shape, x.stride)
        up = x.view(out.shape, x.stride, out.shape[-1])
        limit = 7.0 if kind == "swiglu" else a.get("limit", 0.)
        require(type(limit) in (float, int) and limit >= 0, "invalid AITER gate limit")
        if limit:
            gate = _activation_value("fmin", (gate, float(limit)), x.dtype)
            up = Expr("clamp", (up, -float(limit), float(limit)), torch.float32)
        # Unlike a PyTorch silu(x) * y, the activation stays in FP32 until
        # after the gate product. Preserve this boundary when maps fuse.
        if kind == "swiglu":
            sigmoid = Expr("sigmoid", (Expr("mul", (1.702, gate), torch.float32),), torch.float32)
            activated = Expr("mul", (gate, sigmoid), torch.float32)
            up = Expr("add", (up, 1.), torch.float32)
        else:
            activated = Expr(kind, (gate,), torch.float32)
        expr = _activation_value("mul", (activated, up), out.dtype)
    p.emit("map" if out in fresh else "map_", out, expr)


def _norm(p, name, a, fresh, meta):
    _fields(a, _NORM[name], "use_model_sensitive_rmsnorm gemma_norm x_bias")
    x, weight, bias = a.get("input", a.get("x")), a["weight"], a.get("bias")
    residual = a.get("residual_in", a.get("residual"))
    eps = a.get("epsilon", a.get("variance_epsilon"))
    gemma, mode = a.get("gemma_norm", False), a.get("use_model_sensitive_rmsnorm", 0)
    require(type(eps) in (int, float) and type(gemma) is bool and mode in (0, 1)
            and a.get("x_bias") is None, "unsupported AITER normalization options")
    require(x.dtype in FLOATS and x.shape and x.stride[-1] == 1 and x.size // x.shape[-1] < 2**31,
            "AITER normalization row layout")
    width = x.shape[-1]
    for t in (weight, bias) if "bias" in a else (weight,):
        require(isinstance(t, Tensor) and t.shape == (width,) and t.dtype == x.dtype and t.contiguous,
                "AITER normalization affine parameters")
    inplace = name == "aiter::fused_add_rms_norm_cu"
    functional = not inplace and "out" not in a
    if functional:
        if residual is None:
            outputs = (_result(meta, x),)
        else:
            outputs = (_result(meta[0], x), _result(meta[1], x))
    elif inplace:
        outputs = (x, residual)
    else:
        outputs = (a["out"],) if residual is None else (a["out"], a["residual_out"])
    if residual is not None:
        require(residual.shape == x.shape and residual.dtype == x.dtype and residual.contiguous,
                "AITER residual layout")
    require(len({t.storage for t in outputs}) == len(outputs), "aliased AITER normalization outputs")
    for dst in outputs:
        require(dst.contiguous and dst.dtype == x.dtype and dst.shape == x.shape,
                "AITER normalization destination layout")
        require(dst.storage is not weight.storage and all(t is None or t.storage is not dst.storage or t == dst
                for t in (x, residual)), "overlapping AITER normalization views")
    # Only ordinary norms may participate in PyTorch residual/cat/RoPE
    # patterns. The fused add and Gemma contracts have different rounding.
    kind = "affine_norm" if residual is not None or gemma else "norm"
    if not functional and not all(t in fresh for t in outputs):
        kind = "norm_"
    p.emit(kind, outputs, p.dense(x), residual, weight, bias, width=width, rms=bias is None,
           eps=float(eps), round_norm=bool(mode), fp32_add=residual is not None and not mode, gemma=gemma)
    if functional:
        return outputs[0] if residual is None else outputs


def _rotary(p, name, a, meta):
    separate = name.startswith("aiter::")
    functional = name == "vllm_aiter::rotary_embedding"
    fields = "positions query key head_size is_neox "
    if separate:
        _fields(a, fields + "cos_cache sin_cache is_nope_first", "rot_dim cos_sin_cache_offsets")
        cos, sin = a["cos_cache"], a["sin_cache"]
        require(cos.shape == sin.shape and cos.contiguous and sin.contiguous
                and cos.dtype == sin.dtype == a["query"].dtype, "AITER rotary cache mismatch")
    else:
        _fields(a, fields + "cos_sin_cache", "offsets")
        cache = a["cos_sin_cache"]
        require(len(cache.shape) == 2 and cache.shape[1] % 2 == 0 and cache.contiguous,
                "AITER combined rotary cache layout")
        shape = (cache.shape[0], cache.shape[1] // 2)
        cos, sin = cache.view(shape, cache.stride), cache.view(shape, cache.stride, shape[1])
    q, k, pos, d = a["query"], a["key"], a["positions"], a["head_size"]
    offsets = a.get("cos_sin_cache_offsets", a.get("offsets"))
    require(pos.contiguous and pos.size < 2**31 and pos.dtype in (torch.int32, torch.int64)
            and (not separate or pos.dtype == torch.int64), "AITER rotary position layout")
    require(offsets is None or (offsets.contiguous and offsets.dtype == pos.dtype and offsets.size == pos.size),
            "AITER rotary offset layout")
    require(q.dtype == k.dtype and q.dtype in FLOATS and cos.dtype in FLOATS and len(cos.shape) == 2
            and type(d) is int and d % 2 == 0 and 2 * cos.shape[1] <= d
            and a.get("rot_dim", 2 * cos.shape[1]) == 2 * cos.shape[1], "AITER rotary geometry")

    def rows(t):
        require(len(t.shape) >= 2 and t.stride[-1] == 1, "AITER rotary head layout")
        if not separate and len(t.shape) == 3 and t.shape[0] == pos.size and t.shape[2] == d:
            require(t.stride[1] == d, "AITER rotary head stride")
            t = t.view((pos.size, t.shape[1] * d), (t.stride[0], 1))
        require(t.size == pos.size * t.shape[-1] and t.shape[-1] % d == 0
                and t.stride[-2] >= t.shape[-1] and (len(t.shape) == 2 or t.contiguous),
                "AITER rotary token layout")
        return t

    qr, kr = rows(q), rows(k)
    if functional:
        outputs = _result(meta[0], q), _result(meta[1], k)
    else:
        require(not {q.storage, k.storage}.intersection((cos.storage, sin.storage)), "aliased rotary cache")
        if q.storage is k.storage:
            left, right = sorted((qr, kr), key=lambda t: t.offset)
            require(left.stride[-2] == right.stride[-2] and left.offset + left.shape[-1] <= right.offset
                    and right.offset + right.shape[-1] <= left.offset + left.stride[-2], "overlapping Q/K")
        outputs = q, k
    p.emit("rotary" if functional else "rotary_", tuple(map(rows, outputs)), qr, kr, pos, cos, sin, offsets,
           head_size=d, neox=a["is_neox"], suffix=a.get("is_nope_first", False), round_mul=cos.dtype == q.dtype)
    if functional:
        return outputs


def _flash(p, node, name, a, meta):
    # Inference can discard vendor scratch, not an observed LSE, RNG or mask.
    require(all(u.target is operator.getitem and u.args[1] == 0 for u in node.users),
            "AITER auxiliary attention results are live")
    if name == "aiter::mha_fwd_native_splitkv":
        _fields(a, "q k v out softmax_scale causal return_lse num_splits")
    else:
        _fields(a, "q k v dropout_p softmax_scale is_causal window_size_left window_size_right "
                "return_softmax_lse return_dropout_randval",
                "sink_size cu_seqlens_q cu_seqlens_kv out bias alibi_slopes q_descale k_descale v_descale "
                "sink_ptr gen how_v3_bf16_cvt")
    require(all(a.get(k) is None for k in ("out", "cu_seqlens_q", "cu_seqlens_kv", "bias", "alibi_slopes",
                                          "q_descale", "k_descale", "v_descale", "sink_ptr", "gen"))
            and not any(a.get(k) for k in ("dropout_p", "sink_size", "return_softmax_lse", "return_lse",
                                           "return_dropout_randval")) and a.get("how_v3_bf16_cvt", 1) == 1,
            "unsupported AITER attention options")
    causal = a.get("is_causal", a.get("causal"))
    require(a.get("window_size_left", -1) == -1 and (a.get("window_size_right", -1) == -1
            or (causal and a["window_size_right"] == 0)), "unsupported AITER attention window")
    q, k, v = a["q"], a["k"], a["v"]
    require(len(q.shape) == len(k.shape) == len(v.shape) == 4 and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16), "expected 16-bit BSHD attention")
    b, length, h, d = q.shape
    dv = v.shape[-1]
    require(k.shape[:3] == v.shape[:3] and k.shape[0] == b and k.shape[3] == d and h % k.shape[2] == 0
            and max(b, h) <= 65535 and max(d, dv) <= 256 and d % 64 == dv % 32 == 0
            and type(a["softmax_scale"]) in (int, float), "AITER attention geometry or scale")
    out = _result(meta[0], q, (b, length, h, dv))

    def bhsd(t):
        order = (0, 2, 1, 3)
        return t.view(tuple(t.shape[i] for i in order), tuple(t.stride[i] for i in order))

    p.emit("attention", bhsd(out), bhsd(q), bhsd(k), bhsd(v), None, None,
           scale=float(a["softmax_scale"]), causal=False, manual=False, window=0 if causal else -1)
    return (out,)


def lower_aiter(p, node, args, kw, fresh):
    target = node.target
    if isinstance(target, torch._ops.OpOverloadPacket):
        target = getattr(target, "default", None)
    if not isinstance(target, torch._ops.OpOverload):
        return NotImplemented
    schema = target._schema
    name = schema.name
    if not name.startswith(("aiter::", "aiter_routed::", "vllm_aiter::", "vllm::rocm_aiter_")):
        return NotImplemented
    require(not schema.overload_name, f"unsupported AITER overload {schema}")
    a = {s.name: args[i] if i < len(args) else kw.get(s.name, s.default_value)
         for i, s in enumerate(schema.arguments)}
    if fresh:
        require(all(k in ("out", "residual_out") or not isinstance(v, Tensor) or v not in fresh
                    for k, v in a.items()), "AITER reads uninitialized input")
    meta = node.meta.get("example_value")
    if name in _GATE:
        result = _activation(p, name, a, fresh)
    elif name in _NORM:
        result = _norm(p, name, a, fresh, meta)
    elif name in _ROTARY:
        result = _rotary(p, name, a, meta)
    elif name in _FLASH:
        result = _flash(p, node, name, a, meta)
    else:
        raise Unsupported(f"no HIP conversion for {name}")
    require((result is None) == (not schema.returns), f"unexpected return contract for {name}")
    p.converted_ops.append(name)
    return result
