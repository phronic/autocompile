enum class Act { Linear, Relu, Silu, Gelu, TanhGelu, SwiGLU, SwiGLUFloat };
template<Act A> constexpr bool gated = A == Act::SwiGLU || A == Act::SwiGLUFloat;

// Cast at the same tensor boundaries as separate eager operators. In
// particular the bias belongs to the linear, not to a later tensor add.
template<class T, Act A>
__device__ __forceinline__ void projection_store(T* out, int64_t offset, int col,
        float dot, float dot_up, const T* bias, const T* up_bias, const T* residual) {
#pragma clang fp contract(off)
    if (bias) dot += float(bias[col]);
    float z = float(T(dot));
    if constexpr (A == Act::Relu) z = z < 0.f ? 0.f : z;
    if constexpr (A == Act::Silu || A == Act::SwiGLU) z = z / (1.f + expf(-z));
    if constexpr (A == Act::SwiGLUFloat) z = fast_silu(z);
    if constexpr (A == Act::Gelu) z = (0.5f * z) * (1.f + erff(0.7071067811865475f * z));
    if constexpr (A == Act::TanhGelu) {
        float cube = (z * z) * z;
        z = (0.5f * z) * (1.f + tanhf(0.7978845608028654f * (z + 0.044715f * cube)));
    }
    if constexpr (A != Act::Linear && A != Act::SwiGLUFloat) z = float(T(z));
    if constexpr (gated<A>) {
        if (up_bias) dot_up += float(up_bias[col]);
        z = __fmul_rn(z, float(T(dot_up)));
        if constexpr (A == Act::SwiGLUFloat && std::is_same_v<T, bf16>) z = activation_bf16(z);
        z = float(T(z));
    }
    if (residual) z += float(residual[offset]);
    out[offset] = T(z);
}

// Adjacent projections sharing X (e.g. Q, K and V) can share a grid without
// concatenating or caching their weights. Boundaries are whole blocks, so the
// last tile of each projection can be ragged. One head compiles to no dispatch.
template<class T, int... Columns>
struct ProjectionGroup {
    struct Head { T* out; const T* w; const T* bias; };
    Head heads[sizeof...(Columns)];

    template<int Tile>
    __device__ __forceinline__ Head select(int& block, int& n) const {
        constexpr int widths[] = {Columns...};
        constexpr int last = sizeof...(Columns) - 1;
#pragma unroll
        for (int j = 0; j < last; ++j) {
            int count = 1 + (widths[j] - 1) / Tile;
            if (block < count) {
                n = widths[j];
                return heads[j];
            }
            block -= count;
        }
        n = widths[last];
        return heads[last];
    }
};

// A contiguous group of lanes owns a dot. Short dots share a wave;
// long dots stream consecutive cache lines without a block-wide reduction.
template<class T, Act A, int K, int Width, int... Columns>
__global__ void projection_dots(ProjectionGroup<T, Columns...> group, const T* x,
        const T* up, const T* up_bias, const T* residual, const int64_t* ids,
        int experts, int repeat, int rows) {
    int block = blockIdx.x, N;
    auto [out, w, bias] = group.template select<256 / Width>(block, N);
    int lane = threadIdx.x % Width;
    int col = block * (256 / Width) + threadIdx.x / Width;
    if (col >= N) return;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        int64_t expert = 0, src = row;
        if (ids) {
            expert = ids[row];
            if (expert < 0) expert += experts;
            if (expert < 0 || expert >= experts) { assert(false); continue; }
            src /= repeat;
        }
        const int64_t base = (expert * (gated<A> ? 2 : 1) * N + col) * K;
        const T* wr = w + base;
        const T* xr = x + src * K;
        float sum = 0.f, sum_up = 0.f;
        for (int64_t k = lane; k < K; k += Width) {
            float a = float(xr[k]);
            sum = fmaf(a, float(wr[k]), sum);
            if constexpr (gated<A>) sum_up = fmaf(a, float(up[base+k]), sum_up);
        }
#pragma unroll
        for (int shift = Width / 2; shift; shift /= 2) {
            sum += __shfl_down(sum, shift, Width);
            if constexpr (gated<A>) sum_up += __shfl_down(sum_up, shift, Width);
        }
        if (!lane) projection_store<T,A>(out, row*N + col, col, sum, sum_up, bias, up_bias, residual);
    }
}

#if defined(__gfx942__)
using ProjectionAcc = float __attribute__((ext_vector_type(4)));
using ProjectionBits = short __attribute__((ext_vector_type(4)));
using ProjectionHalf = _Float16 __attribute__((ext_vector_type(4)));

template<class T, int K>
__device__ __forceinline__ ProjectionBits projection_fragment(const T* ptr, int64_t row,
        bool valid, int64_t k) {
    ProjectionBits bits{};
    if (valid) {
        if constexpr (K % 16 == 0) {
            __builtin_memcpy(&bits, ptr + row*K + k, sizeof(bits));
        } else if (k + 4 <= K) {
            __builtin_memcpy(&bits, ptr + row*K + k, sizeof(bits));
        } else {
#pragma unroll
            for (int j=0; j<4; ++j) if (k+j < K) {
                short v;
                __builtin_memcpy(&v, ptr + row*K + k+j, sizeof(v));
                bits[j] = v;
            }
        }
    }
    return bits;
}

template<class T>
__device__ __forceinline__ ProjectionAcc projection_mfma(ProjectionBits a, ProjectionBits b, ProjectionAcc c) {
    if constexpr (std::is_same_v<T,f16>)
        return __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(ProjectionHalf,a),
                __builtin_bit_cast(ProjectionHalf,b), c, 0, 0, 0);
    else
        return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a,b,c,0,0,0);
}
#endif

template<class T, Act A, int K, int... Columns>
__global__ void projection_tiles(ProjectionGroup<T, Columns...> projections, const T* x,
        const T* up, const T* up_bias, const T* residual, int rows) {
    // One physical wave multiplies [16,K] by [K,16]. Lanes 0..15
    // name the row of X and the row of W; the next two bits name the
    // four adjacent K elements. All lanes execute even on boundary tiles.
    int block = blockIdx.x, N;
    auto [out, w, bias] = projections.template select<16>(block, N);
    int col = block*16 + (threadIdx.x & 15);
    int group = threadIdx.x / 16;
    for (int64_t r0 = int64_t(blockIdx.y)*16; r0 < rows; r0 += int64_t(gridDim.y)*16) {
#if defined(__gfx942__)
        int64_t xr = r0 + (threadIdx.x & 15);
        ProjectionAcc acc{}, acc_up{};
#pragma unroll 4
        for (int64_t base=0; base<K; base+=16) {
            int64_t k = base + group*4;
            auto a = projection_fragment<T,K>(x, xr, xr < rows, k);
            auto b = projection_fragment<T,K>(w, col, col < N, k);
            acc = projection_mfma<T>(a,b,acc);
            if constexpr (gated<A>) {
                auto u = projection_fragment<T,K>(up, col, col < N, k);
                acc_up = projection_mfma<T>(a,u,acc_up);
            }
        }
#endif
#pragma unroll
        for (int j=0; j<4; ++j) {
            int64_t row = r0 + group*4 + j;
            if (row >= rows || col >= N) continue;
#if defined(__gfx942__)
            float sum = acc[j], sum_up = acc_up[j];
#else
            float sum = 0.f, sum_up = 0.f;
            for (int k=0; k<K; ++k) {
                float a = float(x[row*K+k]);
                sum = fmaf(a,float(w[int64_t(col)*K+k]),sum);
                if constexpr (gated<A>) sum_up = fmaf(a,float(up[int64_t(col)*K+k]),sum_up);
            }
#endif
            projection_store<T,A>(out, row*N + col, col, sum, sum_up, bias, up_bias, residual);
        }
    }
}

template<class T, Act A, int K, int... Columns>
inline void project(ProjectionGroup<T, Columns...> group, const T* x, const T* up,
        const T* up_bias, const T* residual, const int64_t* ids, int experts,
        int repeat, int rows, hipStream_t stream) {
    static_assert(K > 0 && ((Columns > 0) && ...));
    if constexpr (!std::is_same_v<T,float> && K >= 16 && ((Columns >= 16) && ...)) {
        if (!ids && rows >= 16) {
            int tiles = 1 + (rows-1)/16;
            constexpr int blocks = ((1 + (Columns-1)/16) + ...);
            dim3 grid(blocks, tiles < 65535 ? tiles : 65535);
            projection_tiles<T,A,K><<<grid,64,0,stream>>>(group,x,up,up_bias,residual,rows);
            return;
        }
    }
    constexpr int width = K <= 4 ? 4 : K <= 8 ? 8 : K <= 16 ? 16 : K <= 32 ? 32 : 64;
    constexpr int blocks = ((1 + (Columns-1)/(256/width)) + ...);
    dim3 grid(blocks, rows < 65535 ? rows : 65535);
    projection_dots<T,A,K,width><<<grid,256,0,stream>>>(group,x,up,up_bias,residual,ids,experts,repeat,rows);
}
