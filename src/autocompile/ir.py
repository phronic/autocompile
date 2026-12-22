"""Static, strided tensor IR. Aliases share Storage, never just a node name."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

import torch


class Unsupported(RuntimeError):
    """A graph outside the native contract, detected before any device effects."""


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


FLOATS = (torch.float32, torch.float16, torch.bfloat16)
FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
TYPES = {
    **dict.fromkeys(FP8, "uint8_t"),
    torch.uint8: "uint8_t",
    torch.float32: "float",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.int64: "int64_t",
    torch.int32: "int32_t",
    torch.bool: "bool",
}


def contiguous_strides(shape):
    stride = []
    acc = 1
    for d in reversed(shape):
        stride.append(acc)
        acc *= d
    return tuple(reversed(stride))


def _span(shape, stride):
    return 1 + sum((d - 1) * s for d, s in zip(shape, stride))


@dataclass(frozen=True, eq=False)
class Storage:
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def nbytes(self):
        return _span(self.shape, self.stride) * self.dtype.itemsize


@dataclass(frozen=True)
class Tensor:
    storage: Storage
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int = 0

    @classmethod
    def new(cls, dtype, shape, stride=None):
        shape = tuple(shape)
        stride = contiguous_strides(shape) if stride is None else tuple(stride)
        require(dtype in TYPES, f"unsupported dtype {dtype}")
        require(all(isinstance(n, (int, torch.SymInt)) for n in shape + stride), "non-integer layout")
        require(all(0 < n < 2**31 for n in shape), f"unsupported dimensions {shape}")
        require(all(n >= 0 for n in stride), "negative stride")
        return cls(Storage(dtype, shape, stride), shape, stride)

    def __hash__(self):
        # SymInt is not hashable. Equality still checks the complete view.
        return hash(self.storage)

    @property
    def dtype(self):
        return self.storage.dtype

    @property
    def ctype(self):
        return TYPES[self.dtype]

    @property
    def size(self):
        return prod(self.shape)

    @property
    def contiguous(self):
        return all(
            n == 1 or s == t
            for n, s, t in zip(self.shape, self.stride, contiguous_strides(self.shape))
        )

    def view(self, shape, stride, offset=0):
        shape, stride = tuple(shape), tuple(stride)
        start = self.offset + offset
        require(all(isinstance(n, (int, torch.SymInt)) for n in (*shape, *stride, start)), "non-integer view")
        require(all(n > 0 for n in shape) and all(s >= 0 for s in stride), "empty or negative view")
        end = start + _span(shape, stride)
        require(0 <= start and end * self.dtype.itemsize <= self.storage.nbytes, "view exceeds storage")
        return Tensor(self.storage, shape, stride, start)

    def broadcast(self, shape):
        pad = len(shape) - len(self.shape)
        require(pad >= 0, "broadcast would drop dimensions")
        strides = [0] * pad
        for src, dst, stride in zip(self.shape, shape[pad:], self.stride):
            require(src == dst or src == 1, "incompatible broadcast")
            strides.append(0 if src == 1 else stride)
        return tuple(strides)


@dataclass(frozen=True)
class Expr:
    kind: str
    args: tuple
    dtype: torch.dtype


def tensors(args):
    for arg in args:
        if isinstance(arg, Tensor):
            yield arg
        elif isinstance(arg, Expr):
            yield from tensors(arg.args)


@dataclass(eq=False)
class Op:
    kind: str
    outputs: tuple[Tensor, ...]
    args: tuple
    attrs: dict = field(default_factory=dict)

    @property
    def out(self):
        return self.outputs[0]

    @property
    def work_items(self):
        # A cache append touches the source rows, not the entire destination.
        return self.args[1].size if self.kind == "index_copy_" else self.out.size

    @property
    def mutations(self):
        if self.kind == "tile":
            return tuple(t for step in self.attrs["steps"] for t in step.mutations)
        if self.kind in ("qkv_cache", "norm_cache", "rope_cache"):
            return self.outputs[1:]
        if self.kind in ("index_copy_", "copy_", "add_", "map_", "norm_", "rotary_"):
            return self.outputs
        return ()

    @property
    def mutates(self):
        return bool(self.mutations)


@dataclass
class Program:
    inputs: list[Tensor] = field(default_factory=list)
    symbols: dict[int, torch.SymInt] = field(default_factory=dict)
    ops: list[Op] = field(default_factory=list)
    outputs: tuple = ()
    converted_ops: list[str] = field(default_factory=list)
    _dense: dict[Tensor, Tensor] = field(default_factory=dict)

    def emit(self, kind, out, *args, **attrs):
        outputs = out if isinstance(out, tuple) else (out,)
        op = Op(kind, outputs, args, attrs)
        if op.mutates:
            self._dense.clear()
        self.ops.append(op)
        return out

    def dense(self, x):
        if x is None or x.contiguous:
            return x
        if x not in self._dense:
            self._dense[x] = self.emit("copy", Tensor.new(x.dtype, x.shape), x)
        return self._dense[x]
