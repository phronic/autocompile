// One descriptor set per (dtype, weight layout, M, K, N) per host thread. No
// tensor storage or stream is retained. Column-major BLAS computes Y.T.
struct GemmPlan {
    static constexpr int candidates = 24;
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
    hipblasLtMatmulHeuristicResult_t results[candidates];
    int modes[candidates + 1], count = 0, found = 0;
    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;

    ~GemmPlan() {
        if (y) hipblasLtMatrixLayoutDestroy(y);
        if (x) hipblasLtMatrixLayoutDestroy(x);
        if (w) hipblasLtMatrixLayoutDestroy(w);
        if (op) hipblasLtMatmulDescDestroy(op);
        if (handle) hipblasLtDestroy(handle);
    }

    bool usable(int i, size_t bytes) const {
        return i >= 0 && i < found && !results[i].state && results[i].workspaceSize <= bytes;
    }

    hipblasStatus_t prepare(hipDataType type, int m, int n, int k, bool packed, uint64_t bytes) {
        if (auto e = hipblasLtCreate(&handle)) return e;
        if (auto e = hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F)) return e;
        hipblasOperation_t trans = HIPBLAS_OP_T;
        if (auto e = hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                    &trans, sizeof(trans))) return e;
        if (auto e = hipblasLtMatrixLayoutCreate(&w, type, k, n, k)) return e;
        if (auto e = hipblasLtMatrixLayoutCreate(&x, type, k, m, k)) return e;
        if (auto e = hipblasLtMatrixLayoutCreate(&y, type, n, m, n)) return e;
        if (packed) {
            hipblasLtOrder_t order = HIPBLASLT_ORDER_COL16_4R8;
            auto status = hipblasLtMatrixLayoutSetAttribute(w, HIPBLASLT_MATRIX_LAYOUT_ORDER,
                                                           &order, sizeof(order));
            if (status == HIPBLAS_STATUS_NOT_SUPPORTED) {
                modes[count++] = -1;
                return HIPBLAS_STATUS_SUCCESS;
            }
            if (status) return status;
        }
        hipblasLtMatmulPreference_t pref;
        if (auto e = hipblasLtMatmulPreferenceCreate(&pref)) return e;
        auto e = hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &bytes, sizeof(bytes));
        int limit = packed ? (m > 512 ? candidates : 12) : 8;
        if (!e) e = hipblasLtMatmulAlgoGetHeuristic(handle, op, w, x, y, y, pref, limit, results, &found);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (e == HIPBLAS_STATUS_NOT_SUPPORTED) found = 0;
        else if (e) return e;
        for (int i = 0; i < found; ++i)
            if (usable(i, bytes)) modes[count++] = i + 1;
        modes[count++] = -1;  // hipBLAS can still win, especially on tall reductions.
        return HIPBLAS_STATUS_SUCCESS;
    }
};

extern "C" GemmPlan* autocompile_gemm_create(int count) { return new (std::nothrow) GemmPlan[count]; }
extern "C" void autocompile_gemm_destroy(GemmPlan* plans) { delete[] plans; }

template<int Count>
struct GemmGroup {
    struct Matrix { const void* data; int width; };
    Matrix raw[Count];
};

template<int Count>
inline hipblasStatus_t tuned_gemm(GemmPlan& plan, int* slot, decltype(&hipblasGemmEx) gemm,
        hipblasHandle_t handle, hipDataType type, void* y, const void* x, const void* packed,
        GemmGroup<Count> group, int m, int n, int k, void* scratch, size_t bytes, hipStream_t stream) {
    constexpr float alpha = 1.f, beta = 0.f;
    // Standard BLAS needs the original matrices, never the swizzled copy.
    // Keep the combined pitch even on an unaligned call or cold capture.
    auto standard = [&] {
        auto* dst = static_cast<uint16_t*>(y);
        for (auto head : group.raw) {
            if (auto e = gemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, head.width, m, k, &alpha,
                              head.data, type, k, x, type, k, &beta, dst, type, n,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)) return e;
            dst += head.width;
        }
        return HIPBLAS_STATUS_SUCCESS;
    };
    const void* w = packed ? packed : group.raw[0].data;
    // Layout guards allow narrow views with a new pointer alignment. Do not
    // run or cache a vectorized candidate on a misaligned input.
    if ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15) return standard();
    if (plan.status) return plan.status;
    if (!plan.count) {
        hipStreamCaptureStatus capture;
        if (hipStreamIsCapturing(stream, &capture)) return HIPBLAS_STATUS_EXECUTION_FAILED;
        if (capture != hipStreamCaptureStatusNone) return standard();
        plan.status = plan.prepare(type, m, n, k, packed != nullptr, bytes);
        if (plan.status) return plan.status;
    }
    if (plan.count == 1) return standard();
    auto launch = [&](int mode) {
        // The winning slot may come from a different host thread. Its
        // heuristic list is not a guarantee about this thread's descriptors.
        if (!plan.usable(mode - 1, bytes)) return standard();
        return hipblasLtMatmul(plan.handle, plan.op, &alpha, w, plan.w, x, plan.x, &beta,
                               y, plan.y, y, plan.y, &plan.results[mode-1].algo, scratch, bytes, stream);
    };
    hipblasStatus_t result = HIPBLAS_STATUS_SUCCESS;
    auto error = tune(plan.modes, slot, stream, [&](int mode) {
        result = launch(mode);
        return result ? hipErrorLaunchFailure : hipSuccess;
    }, plan.count, int64_t(m) * n >= (1LL << 34) / k ? 1 : 3);
    return error && !result ? HIPBLAS_STATUS_EXECUTION_FAILED : result;
}
