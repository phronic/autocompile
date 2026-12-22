"""Correctness-gated selection among compiled inference plans."""

from __future__ import annotations

from statistics import median
from threading import Lock
from time import perf_counter_ns

import torch

from .ir import FP8


# Admit lowered operations, not FX spellings. New kinds (including new kinds
# of communication) must establish their replay contract before being timed.
_PURE = frozenset("arange attention cat copy cumsum gather lookup map matmul mean "
                  "mxfp4_linear norm pad project repeat_interleave softmax stack sum topk".split())
_MAX_KEYS = 32
_TOLERANCE = {torch.float32: (2e-5, 1e-5), torch.float16: (2e-3, 1e-3),
              torch.bfloat16: (1.6e-2, 8e-3)}  # rtol, atol


def skip_reason(program):
    """Return why replay is unsafe on the *unfused* program, or None."""
    external = {x.storage for x in program.inputs}
    for op in program.ops:
        if op.mutates or any(x.storage in external for x in op.outputs):
            return f"{op.kind}: mutation cannot be replayed"
        if op.kind in ("all_reduce", "all_gather"):
            return f"{op.kind}: collective cannot be replayed"
        if op.kind not in _PURE:
            return f"{op.kind}: no pure replay contract"
    if program.converted_ops:
        # Eager would execute an external implementation, not the pure native
        # lowering; its host effects and even kernel availability are unknown.
        return "external operator implementation cannot be replayed"
    return None


def _graph_copy(gm):
    # Inductor's passes may edit both the FX graph and its owning module.
    # Copy IR nodes, not tensors, fake tensors, parameters or the user's model.
    graph = torch.fx.Graph()
    env = {}
    for node in gm.graph.nodes:
        env[node] = graph.node_copy(node, env.__getitem__)
    module = torch.fx.GraphModule(gm, graph)
    module.meta = gm.meta.copy()
    return module


def _aliases(inputs, outputs):
    # Compare equivalence classes, not addresses. Identity is stronger than
    # aliasing: returning x and returning x.view_as(x) are distinguishable.
    storages, objects = {}, {}

    def label(t):
        return (storages.setdefault(t.untyped_storage()._cdata, len(storages)),
                objects.setdefault(id(t), len(objects)))

    for t in inputs:
        if isinstance(t, torch.Tensor):
            label(t)
    return tuple(label(t) for t in outputs)


def _mismatch(reference, actual, inputs):
    # Dynamo unboxes a flat sequence of tensors; tuple versus list is private
    # to the backend, while layout, offsets and all alias relationships escape.
    if not isinstance(actual, (list, tuple)) or len(reference) != len(actual):
        return "output structure differs"
    for i, (r, a) in enumerate(zip(reference, actual)):
        if not isinstance(a, torch.Tensor) or (a.shape, a.dtype, a.device, a.layout) != (
                r.shape, r.dtype, r.device, r.layout):
            return f"output {i} shape, dtype, device or layout differs"
        if (a.stride(), a.storage_offset(), a.is_neg(), a.is_conj()) != (
                r.stride(), r.storage_offset(), r.is_neg(), r.is_conj()):
            return f"output {i} stride, offset or view bits differ"
    if _aliases(inputs, reference) != _aliases(inputs, actual):
        return "output identity or storage alias differs"
    for i, (r, a) in enumerate(zip(reference, actual)):
        if a is r:
            continue
        if r.is_floating_point():
            if r.dtype in FP8:
                r, a = r.float(), a.float()
                rtol = atol = 0.
            else:
                rtol, atol = _TOLERANCE[r.dtype]
            same = torch.allclose(a, r, rtol=rtol, atol=atol, equal_nan=True)
        else:
            same = torch.equal(a, r)
        if not same:
            return f"output {i} values differ from eager FX"
    return None


def _timings(candidates, args):
    # Device events miss work done by the host wrapper (especially allocation
    # and argument packing for small graphs). Time synchronized bursts instead.
    # Validation has already initialized all kernel and descriptor caches.
    sync = torch.cuda.current_stream().synchronize
    samples = {name: [] for name, _ in candidates}
    sync()
    slowest = 0
    for _, fn in candidates:
        start = perf_counter_ns()
        fn(*args)
        sync()
        slowest = max(slowest, perf_counter_ns() - start)
    # Same repeat count for all candidates; don't multiply expensive prefills.
    repeats = max(1, min(16, 250_000 // max(slowest, 1)))
    for trial in range(6):
        for name, fn in (reversed(candidates) if trial % 2 else candidates):
            start = perf_counter_ns()
            for _ in range(repeats):
                fn(*args)
            sync()
            samples[name].append(perf_counter_ns() - start)
    return {name: median(data) / (1000 * repeats) for name, data in samples.items()}


def _key(args):
    return tuple((tuple(x.shape), x.stride(), x.dtype, x.device) if isinstance(x, torch.Tensor)
                 else x for x in args)


def _ambiguous_aliases(args):
    # If the validation example uses overlapping arguments a candidate can
    # accidentally return the wrong one and still pass every alias/value test.
    seen = set()
    for x in args:
        if isinstance(x, torch.Tensor):
            storage = x.untyped_storage()._cdata
            if storage in seen:
                return True
            seen.add(storage)
    return False


def _compile_inductor(graph, examples):
    from torch._dynamo.exc import BackendCompilerFailed, Unsupported
    from torch._inductor import compile as compile_fx, exc

    # InductorError was added after 2.6. Only unwrap compiler wrappers when
    # there is a *recognized* unsupported operation or toolchain failure;
    # a wrapped device failure is just as fatal as an unwrapped one.
    from torch._subclasses.fake_tensor import (DataDependentOutputException, DynamicOutputShapeException,
                                               UnsupportedFakeTensorException, UnsupportedOperatorException)

    unsupported = (ImportError, NotImplementedError, Unsupported, UnsupportedOperatorException,
                   UnsupportedFakeTensorException, DynamicOutputShapeException,
                   DataDependentOutputException, exc.InvalidCxxCompiler,
                   exc.MissingOperatorWithoutDecomp, exc.MissingOperatorWithDecomp,
                   exc.CppCompileError) + tuple(getattr(exc, name) for name in
                       ("GPUTooOldForTriton", "TritonMissing") if hasattr(exc, name))
    try:
        return compile_fx(_graph_copy(graph), list(examples),
                          options={"triton.cudagraphs": False, "freezing": False}), None
    except (BackendCompilerFailed, exc.LoweringException, *unsupported) as error:
        cause = error
        while isinstance(cause, (BackendCompilerFailed, exc.LoweringException)):
            cause = getattr(cause, "inner_exception", None) or cause.__cause__ or cause.__context__
        if not isinstance(cause, unsupported):
            raise
        return None, f"Inductor compilation unavailable ({type(cause).__name__}): {cause}"


def compete(graph, examples, native, notify, *, baseline=None):
    """Return a Dynamo backend callable. Caller first guards skip_reason(program).

    notify('hip' | 'hip:baseline' | 'inductor', {name: median_us}, reason) reports
    each decision once. A capture miss runs native once, without publishing a
    permanent decision; a later, non-capturing invocation can still compare.
    """
    for node in graph.graph.nodes:
        if node.op not in ("placeholder", "output") and (
            node.is_impure() or getattr(node.target, "__name__", "") in
                ("_log_api_usage_once", "_set_grad_enabled", "_enter_autocast", "_exit_autocast")
        ):
            notify("hip", {}, f"{node.name}: FX effect cannot be replayed")
            return native
    try:
        inductor, unavailable = _compile_inductor(graph, examples)
    except ImportError as error:  # Optional compiler itself is unavailable.
        inductor, unavailable = None, f"Inductor import unavailable: {error}"
    if inductor is None and baseline is None:
        notify("hip", {}, unavailable)
        return native

    reference = graph.forward
    candidates = {"hip": native}
    if baseline is not None:
        candidates["hip:baseline"] = baseline
    if inductor is not None:
        candidates["inductor"] = inductor
    static = not native.symbol_args and native.tensor_args is None
    lock = Lock()
    choices = {}
    static_choice = None
    full = False

    def dispatch(*args):
        nonlocal static_choice, full
        if static_choice is not None:
            return static_choice(*args)
        key = None if static else _key(args)
        fn = choices.get(key)
        if fn is None:
            decision = None
            with torch.cuda.device(native.device):
                if torch.cuda.is_current_stream_capturing():
                    return native(*args)
                with lock:
                    fn = choices.get(key)
                    if fn is None and len(choices) == _MAX_KEYS:
                        if not full:
                            full = True
                            decision = ("hip", {}, "comparison shape cache is full")
                        fn = native
                    elif fn is None:
                        times = {}
                        if _ambiguous_aliases(args):
                            winner, reason = "hip", "aliased inputs cannot disambiguate validation"
                        else:
                            expected = reference(*args)
                            eligible = []
                            failures = [unavailable] if unavailable else []
                            for name, candidate in candidates.items():
                                try:
                                    output = candidate(*args)
                                except (NotImplementedError, AssertionError) as error:
                                    # A generated wrapper can reject a layout or
                                    # discover an unsupported op on first use.
                                    failures.append(f"{name}: {type(error).__name__}: {error}")
                                    continue
                                problem = _mismatch(expected, output, args)
                                del output
                                if problem is None:
                                    eligible.append((name, candidate))
                                else:
                                    failures.append(f"{name}: {problem}")
                            del expected
                            reason = "; ".join(failures) or None
                            if not eligible:
                                raise RuntimeError(f"no correct compiled candidate: {reason}")
                            times = _timings(eligible, args)
                            winner = min(times, key=times.get)
                        fn = choices[key] = candidates[winner]
                        if static:
                            static_choice = fn
                        decision = (winner, times, reason)
            # A user callback can itself invoke another specialization.
            if decision is not None:
                notify(*decision)
        return fn(*args)

    return dispatch
