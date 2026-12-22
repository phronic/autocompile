# AutoCompile

Compile a PyTorch callable or `nn.Module` for inference. AutoCompile captures the full graph with TorchDynamo and generates a stream-ordered HIP launch plan for supported AMD GPUs. The plan can contain one kernel or several. It needs neither a model registry nor an inference server.

## Install

Use Python 3.10+ on Linux. Install [PyTorch](https://pytorch.org/get-started/locally/) 2.6 or newer for your device **first**, in a clean virtual environment. Then install the checkout:

```sh
python -m pip install .
```

The distribution is `phronic-autocompile`, imported as `autocompile`. Do not install the unrelated PyPI project named `autocompile` in the same environment. For a published Git tag you can instead use:

```sh
python -m pip install 'phronic-autocompile @ git+https://github.com/phronic/autocompile.git@v0.2.0'
```

The wheel bundles HIP sources, not device binaries or a PyTorch build. For native execution use a wave64 AMD GPU, ROCm PyTorch, a matching ROCm development toolkit with `hipcc` (C++17), hipBLAS and hipBLASLt. Put `hipcc` on `PATH` or set `ROCM_HOME` / `ROCM_PATH`. Tensor parallelism also needs RCCL. Optimized paths target gfx942 (MI300 family, including MI325X); not all schedules are available on other architectures. On ROCm, PyTorch still calls the device `cuda`.

**NVIDIA CUDA and CPU use TorchInductor.** This package does not emit native CUDA kernels. Those paths require the normal [torch.compile prerequisites](https://pytorch.org/get-started/locally/), not ROCm. AutoCompile is a compiler entry point, not a replacement for the `torch` tensor library or every `torch.compile` option.

## Run

```python
import torch
import autocompile

class Energy(torch.nn.Module):
    def forward(self, x):
        y = x * 0.25 + 1.0
        return (y * y).mean(dim=0) + 0.125

device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = torch.randn(257, 4093, device=device)
model = Energy().eval()
reports = []
with torch.inference_mode():
    reference = model(x)
    model = autocompile.compile(model, report=reports.append)
    result = model(x)  # lazy compilation and selection
    torch.testing.assert_close(result, reference, atol=1e-5, rtol=2e-5)

plan = reports[-1]
print(plan.winner, plan.timings_us, plan.kernels, plan.schedules)
print(plan.reason, plan.source)
```

Modules are compiled **in place**: object identity, hooks, methods and state-dict names stay intact. For a plain function, call the returned wrapper. Supported graphs include strided pointwise math, views, reductions, batched matmul, linear layers, normalization, attention, rotary embeddings, cache updates and selected AITER, FP8 and MXFP4 operations. AITER is optional. `pip install '.[mimo]'` adds the checkpoint dependencies for `autocompile.mimo`; no weights are included.

## Selection and limits

- By default a supported, replay-safe ROCm graph competes against TorchInductor. The first call validates each candidate against eager FX (values within dtype-specific tolerances, shapes, strides, offsets, types, devices and aliases). It measures alternating bursts of valid backend calls, including host dispatch and current-stream completion, and retains the lowest median. `timings_us` names `hip`, `hip:baseline` when a distinct fixed plan exists, and `inductor` when available. These are selection measurements, not end-to-end latency. A sample validation is not a proof for every value.
- The native compiler keeps specialized paths for common inference patterns and also contracts bounded pointwise DAGs and single-axis sum/mean regions, including live intermediate outputs. It searches block sizes, work per thread, stride-driven iteration orders, row versus column reductions and shared-memory matrix panel layouts. Register usage, resident workgroups, memory traffic and the device's bandwidth/compute balance narrow the candidates before timing. `schedules` describes selected native variants. This is a bounded search, not a global optimality guarantee.
- Compilation and tuning add first-call latency, temporary memory and stream synchronization. Pass `competitive=False` to skip whole-graph comparisons but keep kernel tuning. Use `strict=True` to require HIP, or `autotune=False` to use fixed schedules. Both disable competition; combining either with explicit `competitive=True` raises `ValueError`.
- Mutating graphs, collectives, external operators and other unsafe graphs do not get replayed for whole-graph comparison. Pure subkernels can still tune. Warm all shapes before HIP graph capture; capture never benchmarks. A new dynamic shape encountered during capture runs native without selecting a winner until a normal call. `dynamic=None` follows Dynamo's automatic specialization, `False` specializes shapes and `True` requests symbolic dimensions. The comparison cache holds up to 32 shape/stride keys per guarded graph, then uses native execution for new keys. Kernels use separate size buckets.
- The optional `report` callback receives a `Compilation` per decision. `backend` is `hip` or `inductor`, `winner` names the selected variant and `reason` explains fallback, skipped comparisons or rejected candidates. `kernels`, `source`, `workspace_bytes`, `packed_bytes` and `converted_ops` describe the selected native plan. HIP translation units and shared objects are cached under PyTorch's compiler cache (`TORCHINDUCTOR_CACHE_DIR`); keep that directory private and writable. Only compile trusted code.
- With `pack_weights=True`, eligible fixed-shape gfx942 BF16 parameters can use cached tiled storage. Keep those parameters immutable and recompile after changing them. By default the compiler reads live parameters. `local_tp=True` opts into peer reductions on one fully connected gfx942 node with 2, 4 or 8 ranks mapped in device order. Initialize groups first and run identical collective sequences on all ranks, including capture/replay.
- Native inference is single-device per graph. Unsupported graphs, backward and autocast are delegated to Inductor unless strict. Full-graph capture errors, toolchain errors and failures of all validated candidates surface as errors; there is no silent eager fallback. Verify accuracy and latency on your data and deployment hardware before rollout. PyTorch compiler internals change between versions; pin your validated PyTorch and ROCm combination.

## Verify and release

From a checkout with PyTorch installed:

```sh
python -m pip install build twine check-wheel-contents ruff
ruff check src tests benchmarks
python -m build
python -m twine check --strict dist/*
check-wheel-contents --src-dir src dist/
python -m pip install --force-reinstall --no-deps dist/*.whl
python -m pip check
python -I -m unittest discover -s tests
```

The tests detect ROCm, multiple devices and optional AITER. CPU-only results do **not** validate native code. On an idle GPU, `python benchmarks/search.py --output search.json` compares warmed callable latency on generated workloads against stock `torch.compile`, separately from the selector's timings. `benchmarks/aiter_ops.py` requires AMD AITER. Checkpoint benchmarks have their own model and serving-stack requirements; they are not runtime dependencies.

The `Package` workflow builds a wheel from the sdist and checks both installations on CPU. Pushes and pull requests never publish. To release, match the `vX.Y.Z` tag to `autocompile.__version__`, protect the tag and the `rocm-release` and `pypi` environments, and configure [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/) for `phronic/autocompile`, workflow `package.yml`, environment `pypi`. Dispatch **Package** on that tag with `publish` enabled. It requires an isolated trusted Linux x64 runner labeled `rocm` with the ROCm development stack, Python 3 and ROCm PyTorch installed. Only after GPU tests succeed can the separate OIDC job upload those same artifacts.
