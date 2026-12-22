"""Bind Dynamo size expressions once per call, before allocating or launching."""

from __future__ import annotations

import operator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from .ir import require


# Keep generated kernels independent of Dynamo's symbol names. The host passes
# each distinct expression (extent, stride, workspace offset, ...) by value.
# Emitters can run concurrently; this scope never spans a model execution.
_parameters = ContextVar("autocompile_shape_parameters")


@contextmanager
def parameters():
    slots = {}
    token = _parameters.set(slots)
    try:
        yield slots
    finally:
        _parameters.reset(token)


def dimension(value):
    if isinstance(value, torch.SymInt):
        expr = value.node.expr
        if not expr.is_Integer:
            slots = _parameters.get()
            i = slots.setdefault(expr, len(slots))
            return f"dims.v[{i}]"
        value = int(expr)
    require(type(value) is int and -(2**63) < value < 2**63, "expected a signed layout integer")
    return f"{value}LL"


def _expression(x):
    if isinstance(x, tuple):
        return tuple(_expression(a) for a in x)
    return x.node.expr if isinstance(x, torch.SymInt) else x


def bind(symbols, parameters, size, allocations, views):
    """Return the static layout or a function computing it from scalar FX inputs."""
    layout = (tuple(parameters), size, allocations, views)
    if not symbols and not parameters and type(size) is int:
        # Dynamo can supply constant SymInts even in a static graph (e.g.
        # slice aliases of mutated inputs). ATen needs concrete layout ints.
        def concrete(values):
            return tuple(concrete(v) if isinstance(v, tuple) else int(v) for v in values)

        return (), None, concrete(layout)

    import sympy

    # Several placeholders can name the same guarded symbol (e.g. K and V).
    # Use one representative. Never substitute a concrete tracing-time hint.
    slots = {s.node.expr: i for i, s in symbols.items() if s.node.expr.is_Symbol}
    expressions = _expression(layout)
    for expr in sympy.preorder_traversal(expressions):
        if isinstance(expr, sympy.Symbol):
            require(expr in slots, "size not supplied by an input")
        elif isinstance(expr, sympy.Function):
            require(expr.func.__name__ in ("FloorDiv", "Mod"), "unsupported symbolic layout")
    evaluate = sympy.lambdify(tuple(slots), expressions,
                              modules=[{"FloorDiv": operator.floordiv, "Mod": operator.mod}, "math"],
                              dummify=True, cse=True)
    return tuple(slots.values()), evaluate, None
