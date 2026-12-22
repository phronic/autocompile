"""Functional c10d nodes in Dynamo graphs and their stream-ordered execution."""

import ctypes
from functools import lru_cache
from pathlib import Path
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from .ir import Tensor, Unsupported, require


def lower_collective(p, node, args, kw, device):
    """Lower PyTorch's packet or explicit default overload, before name dispatch."""
    if node.op != "call_function" or getattr(node.target, "__module__", None) != "torch._ops._c10d_functional":
        return None
    ops = torch.ops._c10d_functional
    if node.target in (ops.wait_tensor, ops.wait_tensor.default):
        x = args[0] if args else kw.get("tensor")
        # Both operations already join the caller's stream. An outstanding
        # work handle associated with an external input has no such guarantee.
        require(isinstance(x, Tensor) and any(op.kind in ("all_reduce", "all_gather")
                and op.out.storage is x.storage for op in reversed(p.ops)), "wait on external collective")
        return x
    gather = node.target in (ops.all_gather_into_tensor, ops.all_gather_into_tensor.default)
    if not gather and node.target not in (ops.all_reduce, ops.all_reduce.default):
        return None
    x = args[0] if args else kw.get("input")
    name = args[2] if len(args) > 2 else kw.get("group_name")
    require(isinstance(x, Tensor) and x.dtype in RCCL_TYPES, "unsupported collective input")
    require(isinstance(name, str), "collective requires a static process group name")
    if gather:
        size = args[1] if len(args) > 1 else kw.get("group_size")
        require(x.shape and x.contiguous, "all_gather requires a contiguous nonscalar input")
        # RCCL writes the communicator's actual count, not the FX size hint.
        require(type(size) is int and size == _group(name)[0].size(), "incorrect all_gather group size")
        out = Tensor.new(x.dtype, (size * x.shape[0], *x.shape[1:]))
        return p.emit("all_gather", out, x, group_name=name)
    reduction = args[1] if len(args) > 1 else kw.get("reduce_op")
    require(reduction == "sum", "all_reduce requires sum")
    # The c10d functional kernel materializes contiguous input-order elements,
    # including for a transposed or otherwise strided source.
    return p.emit("all_reduce", Tensor.new(x.dtype, x.shape), p.dense(x), group_name=name)


RCCL_TYPES = {torch.uint8: "ncclUint8", torch.bool: "ncclUint8", torch.int32: "ncclInt32",
              torch.int64: "ncclInt64", torch.float16: "ncclFloat16", torch.float32: "ncclFloat32",
              torch.bfloat16: "ncclBfloat16"}


@lru_cache(None)
def torch_hip():
    # Borrowed handles must not cross library instances, e.g. the wheel's
    # RCCL/hipBLAS and the copies under /opt/rocm on the same host.
    return ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "libtorch_hip.so"))


@lru_cache(None)
def _rccl():
    lib = torch_hip()
    ptr, code = ctypes.c_void_p, ctypes.c_int
    lib.ncclCommGetAsyncError.argtypes = [ptr, ctypes.POINTER(code)]
    lib.ncclGetErrorString.argtypes = [code]
    lib.ncclGetErrorString.restype = ctypes.c_char_p
    return lib


def _group(name):
    try:
        group = dist.distributed_c10d._resolve_process_group(name)
        backend = group._get_backend(torch.device("cuda"))
    except RuntimeError as exc:
        raise Unsupported(f"cannot resolve GPU process group {name!r}: {exc}") from exc
    require(dist.is_nccl_available() and isinstance(backend, dist.ProcessGroupNCCL),
            f"all_reduce requires an NCCL/RCCL process group, got {name!r}")

    require(hasattr(backend, "_comm_ptr") and hasattr(backend, "eager_connect_single_device"),
            "this PyTorch version cannot expose an RCCL communicator")
    return group, backend


_PEER_STRIPES = 32
_PEER_WIDTH = 4096


def plan_peers(program, device, arch):
    """Opt-in SPMD schedule. A rank must never guess its peers' algorithm."""
    world = dist.group.WORLD
    if world is None:
        return
    candidates = [op for op in program.ops if op.kind == "all_reduce"
                  and op.attrs["group_name"] == world.group_name and op.out.dtype == torch.bfloat16
                  and type(op.out.size) is int and op.out.size % 8 == 0
                  and (op.out.size <= _PEER_WIDTH or
                       (op.out.size % _PEER_WIDTH == 0 and op.out.size <= _PEER_STRIPES * _PEER_WIDTH))]
    if not candidates:
        return
    n = world.size()
    require(arch == "gfx942" and n in (2, 4, 8) and world.rank() == device.index
            and torch.cuda.device_count() >= n, "local_tp requires 2/4/8 gfx942 ranks in device order")
    require(all(torch.cuda.can_device_access_peer(i, j) for i in range(n) for j in range(n) if i != j),
            "local_tp requires direct peer access between all ranks")
    for op in candidates:
        op.attrs["peers"] = n


class _PeerGroup(ctypes.Structure):
    _fields_ = [("buffers", ctypes.c_void_p * 8), ("rank", ctypes.c_int)]

    def __init__(self, group, device):
        from torch.distributed import _symmetric_memory as symm

        super().__init__()
        # Per-lane sequence counters followed by two slots of tagged pairs
        # per peer. Clear before rendezvous so a late rank cannot erase data.
        tagged = _PEER_WIDTH // 8 + 2 * group.size() * (_PEER_WIDTH // 2)
        words = _PEER_STRIPES * tagged
        if group.size() == 2:
            # The two-rank batched path can use a single block handshake
            # for each untagged, double-buffered stripe. Keep it separate
            # from the single-vector protocol and its per-lane counters.
            words = tagged + _PEER_STRIPES * (_PEER_WIDTH // 8 + _PEER_WIDTH // 2)
        self.storage = symm.empty(words, dtype=torch.int64, device=device)
        self.storage.zero_()
        torch.cuda.current_stream(device).synchronize()
        self.region = symm.rendezvous(self.storage, group)
        self.rank = group.rank()
        self.buffers = (ctypes.c_void_p * 8)(*self.region.buffer_ptrs)


# One rendezvous per group, not per specialization. The group owns the
# allocation lifetime, including replays after Dynamo evicts a specialization.
_peer_groups = WeakKeyDictionary()


class Communicators:
    """Borrow the traced groups' communicators without creating c10d Work events.

    On ROCm even a *previous* Work's watchdog can query an event during HIP
    capture and abort the process. Enqueue RCCL on the model stream for both
    warm-up and replay. Do not mix library instances or own/destroy a handle.
    """

    def __init__(self, names, device, peer_name=None):
        self.groups = {name: _group(name) for name in names}
        self.lib = _rccl()
        self.reduce = self.lib.ncclAllReduce
        self.gather = self.lib.ncclAllGather
        self.handles = (ctypes.c_void_p * len(names))()
        self.peers = None
        with torch.cuda.device(device):
            if peer_name is not None:
                group = self.groups[peer_name][0]
                if group not in _peer_groups:
                    _peer_groups[group] = _PeerGroup(group, device)
                self.peers = ctypes.byref(_peer_groups[group])
            for i, (group, backend) in enumerate(self.groups.values()):
                if group.bound_device_id != device:
                    backend.eager_connect_single_device(device)
                handle = backend._comm_ptr()
                require(handle, "RCCL communicator is not initialized")
                state = ctypes.c_int()
                err = self.lib.ncclCommGetAsyncError(handle, ctypes.byref(state)) or state.value
                if err:
                    raise RuntimeError(self.error(err))
                self.handles[i] = handle

    def check_alive(self):
        # Group names can be reused after destroy_process_group().
        for name, (group, _) in self.groups.items():
            if dist.distributed_c10d._resolve_process_group(name) is not group:
                raise RuntimeError(f"process group {name!r} changed; recompile the model")

    def error(self, code):
        return "RCCL: " + self.lib.ncclGetErrorString(code).decode()
