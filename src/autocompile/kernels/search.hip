// The compiler supplies a typed scalar program, not an opcode interpreter.
// All layouts cover the same logical coordinates and preserve caller strides.
namespace search {

struct Candidate {
    const void* kernel;
    int threads;
    int64_t blocks;
    double bytes;    // global traffic per useful element, including stride cost
    double padding;  // ratio of issued to useful work
};

template<int N> struct Space { Candidate variants[N]; };

// The low byte names the launch. Store the actual register count and
// resident waves in the same atomically published word for plan reports.
template<int N, class Op>
inline hipError_t choose(Op op, Space<N> space, double flops, int* choices,
                         int64_t dynamic_work, hipStream_t stream) {
    static_assert(N < 256);
    int* slot = choices;
    if (slot && dynamic_work) slot += 64 - __builtin_clzll(dynamic_work);
    auto launch = [&](int mode) {
        const auto& v = space.variants[(mode & 255) - 1];
        void* args[] = {&op};
        return hipLaunchKernel(v.kernel, dim3(v.blocks), dim3(v.threads), args, 0, stream);
    };
    if (!slot || N == 1) return launch(1);
    if (int mode = __atomic_load_n(slot, __ATOMIC_RELAXED)) return launch(mode);
    hipStreamCaptureStatus capture;
    if (auto err = hipStreamIsCapturing(stream, &capture)) return err;
    if (capture != hipStreamCaptureStatusNone) return launch(1);

    int device;
    hipDeviceProp_t gpu;
    if (auto err = hipGetDevice(&device)) return err;
    if (auto err = hipGetDeviceProperties(&gpu, device)) return err;
    // Approximate peak FP32 operations per byte of external bandwidth. Some
    // drivers don't publish memory clocks; occupancy still bounds those cases.
    double bandwidth = 2.0 * gpu.memoryClockRate * (gpu.memoryBusWidth / 8);
    double compute = 2.0 * gpu.clockRate * gpu.multiProcessorCount * gpu.warpSize;
    double compute_bytes = compute > 0 ? flops * bandwidth / compute : 0;
    // Always time the original schedule plus the three most promising
    // alternatives. Hardware estimates prune; elapsed time decides.
    constexpr int limit = N < 4 ? N : 4;
    int ids[limit] = {}, count = 0;
    double scores[limit] = {};
    for (int i = 0; i < N; ++i) {
        const Candidate& v = space.variants[i];
        if (v.blocks <= 0 || v.blocks > INT32_MAX) continue;
        hipFuncAttributes attr;
        if (auto err = hipFuncGetAttributes(&attr, v.kernel)) return err;
        if (v.threads > attr.maxThreadsPerBlock) continue;
        int active;
        if (auto err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, v.kernel, v.threads, 0)) return err;
        if (!active) continue;
        int waves = active * v.threads / gpu.warpSize;
        double available = double(v.blocks) * v.threads / (gpu.warpSize * gpu.multiProcessorCount);
        double resident = fmin(double(waves), available);
        // Useful traffic, partial tiles, launch parallelism and VGPR/LDS
        // occupancy all matter. Penalize local-memory spills separately.
        double cost = fmax(v.bytes, compute_bytes) * v.padding;
        cost *= (1.0 + attr.numRegs / 256.0 + attr.localSizeBytes / 64.0) / fmin(resident, 8.0);
        if (!i) cost = 0;
        int rank = count;
        while (rank && cost < scores[rank-1]) {
            if (rank < limit) {
                scores[rank] = scores[rank-1];
                ids[rank] = ids[rank-1];
            }
            --rank;
        }
        if (rank < limit) {
            scores[rank] = cost;
            ids[rank] = (i + 1) | ((attr.numRegs & 4095) << 8) | ((waves & 1023) << 20);
            if (count < limit) ++count;
        }
    }
    if (!count) return hipErrorInvalidConfiguration;
    int repeats = space.variants[0].blocks >= 16384 ? 1 : 3;
    return tune(ids, slot, stream, launch, count, repeats);
}

// Striped lanes fetch one contiguous run per issue. Blocked lanes own
// adjacent values (vectorizable); permuted lanes follow a different axis.
template<class Op, int Threads, int Items, bool Blocked, bool Permuted>
__global__ __launch_bounds__(Threads) void point_kernel(Op op) {
    int64_t base = int64_t(blockIdx.x) * Threads * Items;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        int64_t i = base + (Blocked ? threadIdx.x * Items + j : threadIdx.x + j * Threads);
        if (i < op.size()) op.apply(Permuted ? op.permute(i) : i);
    }
}

template<class Op, int Threads, int Items, bool Blocked, bool Permuted>
inline Candidate point(int64_t n, double bytes) {
    constexpr int tile = Threads * Items;
    int64_t blocks = 1 + (n-1) / tile;
    return {reinterpret_cast<const void*>(point_kernel<Op, Threads, Items, Blocked, Permuted>),
            Threads, blocks, bytes, double(blocks * tile) / n};
}

// A block covers Threads/Lanes results. For a strided reduction, first
// traverse the *other* axis with adjacent lanes and transpose through LDS.
template<class Op, int Threads, int Lanes, bool Column>
__global__ __launch_bounds__(Threads) void fold_kernel(Op op) {
    constexpr int rows = Threads / Lanes;
    const int t = threadIdx.x;
    const int64_t start = int64_t(blockIdx.x) * rows;
    int64_t i = start + (Column ? t % rows : t / Lanes);
    float acc = 0.f;
    if (i < op.size()) {
        for (int64_t j = Column ? t / rows : t % Lanes; j < op.width(); j += Lanes)
            op.add(i, j, acc);
    }
    if constexpr (Column) {
        __shared__ float scratch[rows][Lanes + 1];
        scratch[t % rows][t / rows] = acc;
        __syncthreads();
        i = start + t / Lanes;
        acc = scratch[t / Lanes][t % Lanes];
    }
    if constexpr (Lanes > 64) {
        static_assert(Lanes == Threads && Threads == 256);
        __shared__ float partial[4];
        acc = reduction_all<false>(acc, partial);
    } else {
        #pragma unroll
        for (int delta = Lanes/2; delta; delta /= 2) acc += __shfl_xor(acc, delta, Lanes);
    }
    if (t % Lanes == 0 && i < op.size()) op.finish(i, acc);
}

template<class Op, int Threads, int Lanes, bool Column>
inline Candidate fold(int64_t n, int64_t k, double bytes) {
    constexpr int rows = Threads / Lanes;
    int64_t blocks = 1 + (n-1) / rows;
    double padded = double(blocks * rows) / n * (1 + (k-1) / Lanes) * Lanes / k;
    return {reinterpret_cast<const void*>(fold_kernel<Op, Threads, Lanes, Column>),
            Threads, blocks, bytes, padded};
}

// Fallback for general strided / broadcasted batch matmul, not the packed
// linear path. The load order of each panel is independent of its LDS layout.
template<class Op, int M, int N, int K, bool TransA, bool TransB>
__global__ __launch_bounds__(256) void matrix_kernel(Op op) {
    constexpr int rows = 256/N;
    static_assert(M % rows == 0);
    const int64_t m = op.m(), n = op.n(), k = op.k();
    const int64_t tiles_n = (n-1)/N + 1, tiles_m = (m-1)/M + 1;
    const int64_t b = blockIdx.x / (tiles_m * tiles_n);
    const int64_t r0 = blockIdx.x / tiles_n % tiles_m * M, c0 = blockIdx.x % tiles_n * N;
    const int tid = threadIdx.x, r = tid/N, c = tid%N;
    __shared__ float a[M][K+1], w[K][N+1];
    float acc[M/rows]{};
    for (int64_t start = 0; start < k; start += K) {
        #pragma unroll
        for (int p = tid; p < M*K; p += 256) {
            int i = TransA ? p % M : p / K, j = TransA ? p / M : p % K;
            a[i][j] = r0+i < m && start+j < k ? op.left(b, r0+i, start+j) : 0.f;
        }
        #pragma unroll
        for (int p = tid; p < N*K; p += 256) {
            int j = TransB ? p % K : p / N, l = TransB ? p / K : p % N;
            w[j][l] = start+j < k && c0+l < n ? op.right(b, start+j, c0+l) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            #pragma unroll
            for (int i = 0; i < M/rows; ++i) acc[i] = fmaf(a[r+i*rows][j], w[j][c], acc[i]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < M/rows; ++i) {
        int64_t row = r0 + r + i*rows;
        if (row < m && c0+c < n) op.store((b*m + row)*n + c0+c, acc[i]);
    }
}

template<class Op, int M, int N, int K, bool TransA, bool TransB>
inline Candidate matrix(int64_t batches, int64_t m, int64_t n, int64_t k, double left, double right) {
    int64_t rm = 1 + (m-1)/M, cn = 1 + (n-1)/N;
    double padded = double(rm*M) / m * (cn*N) / n * ((1 + (k-1)/K)*K) / k;
    double cost = k * (left/N + right/M) + sizeof(typename Op::Element);
    return {reinterpret_cast<const void*>(matrix_kernel<Op, M, N, K, TransA, TransB>),
            256, batches * rm * cn, cost, padded};
}
} // namespace search
