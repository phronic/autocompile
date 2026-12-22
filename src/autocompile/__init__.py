"""Compile a PyTorch model in place. No SGLang or model registry required."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import update_wrapper
from pathlib import Path
from typing import TypeVar

import torch

from .ir import Unsupported

__version__ = "0.2.0"
__all__ = ["Compilation", "compile"]
_Model = TypeVar("_Model", bound=Callable)


@dataclass(frozen=True)
class Compilation:
    """One guarded specialization, reported once on a cache miss, not per call."""

    backend: str
    kernels: tuple[str, ...] = ()
    workspace_bytes: int | None = 0  # None when determined by runtime dimensions
    source: Path | None = None
    reason: str | None = None
    _tuning: tuple = field(default=(), repr=False, compare=False)
    packed_bytes: int = 0
    converted_ops: tuple[str, ...] = ()
    winner: str = "hip"
    timings_us: dict[str, float] = field(default_factory=dict, hash=False)

    @property
    def schedules(self) -> dict[str, str]:
        """Measured choices populated after running the specialization."""
        result = {}
        for i, ((label, dtype, geometry, flags), slots) in enumerate(self._tuning):
            for j, mode in enumerate(slots):
                if mode:
                    if label.startswith("search/"):
                        options, _ = flags
                        detail = options[(mode & 255) - 1]
                        registers, waves = (mode >> 8) & 4095, mode >> 20
                        bucket = f" work<2^{j}" if j else ""
                        result[f"{i}: {label} {dtype} {geometry}{bucket}"] = (
                            f"{detail} / {registers} registers / {waves} resident waves per CU")
                        continue
                    if label.startswith("gemm"):
                        result[f"{i}: {label} {dtype} {geometry}"] = (
                            "hipBLAS" if mode < 0 else f"hipBLASLt candidate {mode}")
                        continue
                    m = j + 1 if j < len(slots) - 1 else f"{len(slots)}+"
                    name = f"{i}: {label} {dtype} {m}x{geometry}"
                    if label.startswith("attention"):
                        result[name] = (f"{-mode} query heads per shared KV tile" if mode < 0
                                        else f"{mode} value channels per block")
                    elif label.startswith("mxfp4"):
                        result[name] = {1: "cooperative grid", 2: "stream-ordered stages",
                                        3: "fused down + route combine",
                                        4: "grouped 16x32 / 8+4 waves", 5: "grouped 16x32 / 4+2 waves",
                                        6: "grouped 16/32x64 / 2+1 waves", 7: "grouped 32/64x64 / 1+1 waves",
                                        8: "grouped 16/32x32 / 4+2 waves"}[mode]
                    else:
                        tile, width = divmod(mode, 100)
                        rows, cols = divmod(tile, 100)
                        if rows:
                            result[name] = f"mfma {rows}x{cols} / {width} waves"
                        else:
                            kind = "paired vector" if cols == 2 else "vector"
                            result[name] = f"{kind} / {width} lanes"
        return result


def _native(graph, inputs, autotune, local_tp, weight_cache, competitive):
    tensors = [x for x in inputs if isinstance(x, torch.Tensor)]
    if not torch.version.hip or not tensors or tensors[0].device.type != "cuda":
        raise Unsupported("native HIP requires tensor inputs on a ROCm device")
    if not all(isinstance(x, (torch.Tensor, torch.SymInt)) for x in inputs):
        raise Unsupported("expected tensors or guarded size inputs")
    device = tensors[0].device
    if any(x.device != device for x in tensors):
        raise Unsupported("native HIP requires one device per graph")
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        raise Unsupported("backward required; use torch.inference_mode() for inference")
    if torch.is_autocast_enabled():
        raise Unsupported("autocast requires the PyTorch precision policy")
    props = torch.cuda.get_device_properties(device)
    if props.warp_size != 64:
        raise Unsupported("native kernels require a wave64 GPU")

    from .frontend import lower
    from .fusion import fuse
    from .runtime import build

    program = lower(graph, device)
    reason = None
    if competitive:
        from .competition import skip_reason

        reason = skip_reason(program)
    arch = props.gcnArchName.split(":")[0]
    if local_tp:
        from .collectives import plan_peers

        plan_peers(program, device, arch)
    if arch != "gfx942" or program.symbols:
        weight_cache = None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            weight_cache = None
            if competitive:
                reason = "cannot compile competitors during graph capture"
        packed, fixed = fuse(program, inputs, weight_cache, compare=competitive and not reason)
        native = build(program, device, arch, autotune, packed)
        baseline = None
        if fixed is not None and (native.tuning or any(op.kind in ("region", "fold") for op in program.ops)):
            baseline = build(fixed, device, arch, False, packed)
    return native, baseline, reason


def compile(
    model: _Model,
    *,
    strict: bool = False,
    dynamic: bool | None = None,
    autotune: bool = True,
    competitive: bool | None = None,
    pack_weights: bool = False,
    local_tp: bool = False,
    report: Callable[[Compilation], None] | None = None,
) -> _Model:
    """Compile the entire callable; modules retain their identity and state dict.

    >>> model = compile(model.eval())  # doctest: +SKIP
    >>> with torch.inference_mode():  # doctest: +SKIP
    ...     logits = model(input_ids=ids)

    Like torch.compile, compilation is lazy. On ROCm, supported inference
    graphs become one native launch plan. Tensor-parallel sums and gathers use
    the traced group's RCCL communicator on the model stream, not c10d Work.
    Other graphs (including autograd) go through TorchInductor, not eager Python.
    Graph breaks and native build failures are errors. Use strict=True to require
    native HIP and report=print to see each plan and generated source location.
    Supported AITER inference calls in the graph become native operations
    automatically. The report's converted_ops lists their dispatcher names
    before fusion; kernels lists the launches left after optimization.
    dynamic follows torch.compile: by default, specialize the first call and
    make changing dimensions symbolic on demand. Pass False for fixed shapes.

    Autotuning times eligible pure kernels on the current stream. By default
    pure ROCm graphs also compare native schedules against TorchInductor
    after checking results against eager FX. The report includes winner,
    timings_us and any disqualification reason. Selection is per guarded
    shape, not a promise about later inputs. Mutation and communication
    disable whole-graph replay. Pass competitive=False to keep native kernel
    search without compiling competitors. strict=True and autotune=False
    each disable competition.

    For fixed-weight inference, pack_weights=True lets static gfx942 plans
    cache tiled copies of eligible BF16 nn.Parameter matrices and combine
    parallel projections. Keep parameters unchanged for the compiled
    callable's lifetime; recompile after loading or editing weights. Warm up
    before graph capture. The default keeps reading live weights, including
    during replay. packed_bytes reports storage referenced by a plan; plans
    from the same compile call can share it.
    HIP graph capture uses stream-ordered expert stages; warm up process
    groups before capture and keep them alive until the graph is released.
    Set local_tp=True for one fully connected gfx942 node (2, 4 or 8 ranks,
    rank i on visible device i). This allows short BF16 sums to use direct
    peer memory and fuse with residual RMSNorm. All ranks must run the same
    compiled collectives in order on one stream, including during replay.
    Set autotune=False for asynchronous first execution with fixed schedules.
    A graph capture never benchmarks: warm up first to capture tuned kernels.
    """
    if not callable(model):
        raise TypeError("expected an nn.Module or callable")

    if competitive is None:
        competitive = autotune and not strict
    if competitive and (strict or not autotune):
        raise ValueError("competitive=True requires autotune=True and strict=False")
    weight_cache = {} if pack_weights else None

    def backend(graph, inputs):
        try:
            native, baseline, skipped = _native(graph, inputs, autotune, local_tp, weight_cache, competitive)
        except Unsupported as exc:
            if strict:
                raise
            from torch._inductor import compile as inductor_compile

            executable = inductor_compile(graph, inputs)
            if report is not None:
                report(Compilation("inductor", winner="inductor", reason=str(exc)))
            return executable

        def notify(winner, timings, reason):
            if report is None:
                return
            if winner == "inductor":
                report(Compilation("inductor", winner=winner, timings_us=timings, reason=reason))
                return
            executable = baseline if winner == "hip:baseline" else native
            report(Compilation(
                "hip", executable.kernels, executable.workspace_bytes, executable.source,
                _tuning=executable.tuning, packed_bytes=executable.packed_bytes,
                converted_ops=executable.converted_ops, winner=winner, timings_us=timings, reason=reason,
            ))

        if competitive and not skipped:
            from .competition import compete

            return compete(graph, inputs, native, notify, baseline=baseline)
        notify("hip", {}, skipped)
        return native

    from torch._dynamo.comptime import comptime

    from .aiter import specialize_hardware

    is_module = isinstance(model, torch.nn.Module)
    invoke = model._call_impl if is_module else model

    def entry(*args, **kwargs):
        comptime(specialize_hardware)
        return invoke(*args, **kwargs)

    # Dynamo stores guards on the code object, not the function. Models often
    # share a decorator's code object. Give each runtime its own specialization
    # cache instead of changing the process-wide recompile limit.
    entry.__code__ = entry.__code__.replace()
    compiled = torch.compile(entry, backend=backend, fullgraph=True, dynamic=dynamic)
    if is_module:
        # Same in-place call slot as Module.compile; hooks and checkpoint keys
        # stay on the original module and custom methods still call self(...).
        model._compiled_call_impl = compiled
        return model
    return update_wrapper(compiled, model)
