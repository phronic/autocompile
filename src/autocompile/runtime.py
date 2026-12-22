"""Stream-safe storage planning, cached native builds, and model dispatch."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import local
from weakref import finalize

import torch
from filelock import FileLock

from . import shapes
from .codegen import Emitter, TUNING_SLOTS
from .collectives import Communicators, torch_hip
from .ir import TYPES, require, tensors


def _workspace(ops, external):
    # Views extend the lifetime of their base. No input is reused as output of
    # the same launch, even if the last read and first write have equal shapes.
    last = {}
    for i, op in enumerate(ops):
        for t in (*op.outputs, *tensors(op.args)):
            last[t.storage] = i
    release = [[] for _ in ops]
    offsets, free, symbolic_free, size = {}, [], {}, 0
    for i, op in enumerate(ops):
        for t in op.outputs:
            buf = t.storage
            if buf in external or buf in offsets:
                continue
            n = ((buf.nbytes + 255) // 256) * 256
            if isinstance(n, torch.SymInt):
                # Do not guard on the relative sizes of two changing buffers.
                # Exact symbolic matches can share a slot for every legal size.
                pool = symbolic_free.setdefault(n.node.expr, [])
                if pool:
                    offset = pool.pop()
                else:
                    offset = size
                    size += n
                release[last[buf]].append((pool, offset))
            else:
                block = min((item for item in free if item[0] >= n), key=lambda b: b[0], default=None)
                if block is None:
                    offset = size
                    size += n
                else:
                    free.remove(block)
                    capacity, offset = block
                    if capacity > n:
                        free.append((capacity - n, offset + n))
                release[last[buf]].append((free, (n, offset)))
            offsets[buf] = offset
        for pool, block in release[i]:
            pool.append(block)
    return offsets, size


@lru_cache(None)
def _compiler():
    compiler = shutil.which("hipcc")
    if not compiler:
        home = os.getenv("ROCM_HOME", os.getenv("ROCM_PATH", "/opt/rocm"))
        compiler = shutil.which(str(Path(home) / "bin" / "hipcc"))
    if compiler is None:
        raise RuntimeError("Native AutoCompile requires hipcc. Install the ROCm development toolkit "
                           "and put hipcc on PATH or set ROCM_HOME to its installation directory.")
    version = subprocess.check_output([compiler, "--version"], text=True)
    return compiler, version


class _GemmPlans(local):
    """hipBLASLt descriptors are mutable. Never share them across host threads."""

    def __init__(self, library, count):
        create, destroy = library.autocompile_gemm_create, library.autocompile_gemm_destroy
        create.restype = ctypes.c_void_p
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = None
        address = create(count)
        if not address:
            raise MemoryError("allocating hipBLASLt plans")
        self.ptr = ctypes.c_void_p(address)
        finalize(self.ptr, destroy, address)


def _library(source, arch, distributed, blas, gemm_count):
    # Share Torch's cache location and atomic, content-addressed source writer.
    # Publish the shared object only after both HIP compilation and linking succeed.
    from torch._inductor.codecache import write

    compiler, version = _compiler()
    flags = [compiler, "-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off",
             f"--offload-arch={arch}"]
    libs = ["-lhipblaslt"] if gemm_count else []
    key, path = write(source, "hip", extra=repr((flags, version, torch.version.hip, libs)))
    path = Path(path)
    so = path.with_suffix(".so")
    if not so.exists():
        with FileLock(str(path.with_suffix(".lock"))):
            if not so.exists():
                with tempfile.TemporaryDirectory(dir=so.parent) as tmp:
                    result = Path(tmp) / f"{key}.so"
                    proc = subprocess.run([*flags, str(path), *libs, "-o", str(result)],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    if proc.returncode:
                        raise RuntimeError(f"HIP compilation failed for {path}:\n{proc.stdout}")
                    result.replace(so)
    library = ctypes.CDLL(str(so))
    fn = library.autocompile_run
    count = 4 + 4 * distributed + 2 * blas + bool(gemm_count)
    fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_void_p] * count
    fn.restype = ctypes.c_uint64
    if blas:
        gemm = torch_hip().hipblasGemmEx
        plans = _GemmPlans(library, gemm_count) if gemm_count else None

        def dispatch(*args):
            # PyTorch binds the handle and workspace to the calling stream.
            # Never retain that handle across calls, threads, or captures.
            handle = torch.cuda.current_blas_handle()
            if plans is not None:
                return fn(*args, gemm, handle, plans.ptr)
            return fn(*args, gemm, handle)

        return dispatch, path
    return fn, path


class Executable:
    def __init__(self, program, device, arch, autotune, packed):
        self.device = device
        # Use the same allocation and stream primitives as Inductor's GPU
        # wrapper. Both honor the active device/stream without Python objects.
        self.allocate = torch._C._dynamo.guards._empty_strided_cuda
        self.raw_stream = torch._C._cuda_getCurrentRawStream
        self.packed = packed
        self.packed_bytes = sum(x.nbytes for x in packed.values) if packed else 0
        slots = {x.storage: i for i, x in enumerate(program.inputs)}
        self.mutations = tuple(slots[t.storage] for op in program.ops
                               for t in op.mutations if t.storage in slots)
        allocated = []
        for t in program.outputs:
            if t.storage not in slots:
                slots[t.storage] = len(slots)
                allocated.append(t.storage)
        self.dtypes = tuple(b.dtype for b in allocated)
        self.results = tuple(slots[t.storage] for t in program.outputs)
        self.ptrs = ctypes.c_void_p * len(slots)
        self.tensor_args = tuple(i for i in range(len(program.inputs) + len(program.symbols))
                                 if i not in program.symbols) if program.symbols else None
        offsets, size = _workspace(program.ops, slots)
        addresses = {buf: f"static_cast<{TYPES[buf.dtype]}*>(p[{i}])" for buf, i in slots.items()}
        with shapes.parameters() as params:
            for buf, off in offsets.items():
                addresses[buf] = f"reinterpret_cast<{TYPES[buf.dtype]}*>(scratch + {shapes.dimension(off)})"
            emitter = Emitter(addresses, arch, autotune)
            for op in program.ops:
                emitter.emit(op)
        size += emitter.gemm_workspace
        self.workspace_bytes = size if type(size) is int else None
        allocations = tuple((b.shape, b.stride) for b in allocated)
        views = tuple((t.shape, t.stride, t.offset)
                      if t.offset or t.shape != t.storage.shape or t.stride != t.storage.stride else ()
                      for t in program.outputs)
        self.symbol_args, self.evaluate, self.layout = shapes.bind(
            program.symbols, params, size, allocations, views)
        self.dimensions = ctypes.c_int64 * len(params) if params else None
        self.kernels = tuple(emitter.kernels)
        self.converted_ops = tuple(program.converted_ops)
        # Per executable (thus per device), not process-wide. Only the host
        # launch stub consults these slots, never a captured device kernel.
        self.choices = ((ctypes.c_int * TUNING_SLOTS) * len(emitter.tuning))() if autotune and emitter.tuning else None
        self.tuning = tuple(zip(emitter.tuning, self.choices)) if self.choices is not None else ()
        self.comms = Communicators(emitter.groups, device, emitter.peer_name) if emitter.groups else None
        self.run, self.source = _library(emitter.source(len(params)), arch, self.comms is not None,
                                         emitter.blas, len(emitter.gemm_plans))

    def __call__(self, *inputs):
        # Dynamo guards device, shape, dtype and strides. Check opt-in
        # immutable bindings before any user-visible mutation on this call.
        with torch.cuda.device(self.device.index):
            layout = self.layout
            if self.evaluate is not None:
                layout = self.evaluate(*(inputs[i] for i in self.symbol_args))
            dims, size, allocations, views = layout
            buffers = list(inputs) if self.tensor_args is None else [inputs[i] for i in self.tensor_args]
            if self.packed:
                buffers.extend(self.packed.bind(inputs))
            for dtype, (shape, stride) in zip(self.dtypes, allocations):
                buffers.append(self.allocate(shape, stride, dtype))
            scratch = self.allocate((size,), (1,), torch.uint8) if size else None
            params = self.dimensions(*dims) if self.dimensions else None
            for i in self.mutations:
                torch.autograd.graph.increment_version(buffers[i])
            ptrs = self.ptrs(*map(torch.Tensor.data_ptr, buffers))
            space = scratch.data_ptr() if scratch is not None else None
            stream = self.raw_stream(self.device.index)
            if self.comms is None:
                code = self.run(ptrs, space, stream, params, self.choices)
            else:
                self.comms.check_alive()
                code = self.run(ptrs, space, stream, params, self.choices,
                                self.comms.reduce, self.comms.gather, self.comms.handles, self.comms.peers)
            if code:
                index = (code >> 32) - 1
                kernel = self.kernels[index]
                err = code & 0xffffffff
                if kernel in ("all_reduce", "all_gather"):
                    msg = self.comms.error(err)
                else:
                    api = "hipBLAS" if kernel.startswith("gemm") else "HIP"
                    msg = f"{api} error {err}"
                raise RuntimeError(f"{msg} at launch {index} ({kernel})")
            results = []
            for slot, view in zip(self.results, views):
                base = buffers[slot]
                if view:
                    shape, stride, offset = view
                    base = base.as_strided(shape, stride, base.storage_offset() + offset)
                results.append(base)
            return tuple(results)


def build(program, device, arch, autotune, packed):
    require(program.inputs, "missing graph inputs")
    return Executable(program, device, arch, autotune, packed)
