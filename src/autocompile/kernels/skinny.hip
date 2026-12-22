// Small-M GEMM on gfx942. Tile=4 treats the sixteen independent 4x4
// products of a wave as K slices. Tile=16 uses a whole wave per product.
// Both read the original nn.Linear layout, eight consecutive elements/lane.
#if defined(__gfx942__)
using ProjectionPack = short __attribute__((ext_vector_type(8), may_alias));

template<class T>
__device__ __forceinline__ ProjectionPack load_projection(const T* ptr) {
    ProjectionPack bits;
    __builtin_memcpy(&bits, __builtin_assume_aligned(ptr, 16), sizeof(bits));
    return bits;
}

// Each weight is streamed once. Keep the much smaller activation in cache.
template<class T>
__device__ __forceinline__ ProjectionPack load_weight(const T* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const ProjectionPack*>(ptr));
}

template<class T, int Tile>
__device__ __forceinline__ ProjectionAcc multiply_pack(ProjectionPack x, ProjectionPack w,
                                                       ProjectionAcc sum) {
    auto multiply = [](ProjectionBits a, ProjectionBits b, ProjectionAcc c) {
        if constexpr (Tile == 16) return projection_mfma<T>(a, b, c);
        else if constexpr (std::is_same_v<T, f16>)
            return __builtin_amdgcn_mfma_f32_4x4x4f16(__builtin_bit_cast(ProjectionHalf, a),
                    __builtin_bit_cast(ProjectionHalf, b), c, 0, 0, 0);
        else return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a, b, c, 0, 0, 0);
    };
    sum = multiply(__builtin_shufflevector(x,x,0,1,2,3), __builtin_shufflevector(w,w,0,1,2,3), sum);
    return multiply(__builtin_shufflevector(x,x,4,5,6,7), __builtin_shufflevector(w,w,4,5,6,7), sum);
}

// Reduce K and scatter separate matrix fragments to opposite halves of
// the butterfly. Four 4x4 products can fill all 64 output lanes.
__device__ __forceinline__ float exchange(float a, float b, int bit, int lane) {
    return (lane & bit ? b : a) + __shfl_xor(lane & bit ? a : b, bit);
}

__device__ __forceinline__ float scatter4(ProjectionAcc a, int lane) {
    return exchange(exchange(a[0], a[2], 8, lane), exchange(a[1], a[3], 8, lane), 4, lane);
}
#endif

template<class T, Act A, int K, int Rows, int Cols, int Waves, int M, int... Columns>
__global__ __launch_bounds__(Waves * 64) void projection_split(
        ProjectionGroup<T, Columns...> projections, const T* x, const T* up,
        const T* up_bias, const T* residual, int rows) {
#if defined(__gfx942__)
    constexpr bool gate = gated<A>, wide = Cols == 8;
    constexpr int tile = Rows >= 16 ? 16 : 4, stride = Waves * 64 / tile * 8;
    constexpr bool tall = Rows == 2 * tile;
    static_assert(K % 8 == 0 && (Rows == tile || tall) && (Cols == tile || wide));
    static_assert(!wide || (!gate && tile == 4));
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    int block = blockIdx.x, n;
    auto [out, w, bias] = projections.template select<Cols>(block, n);
    const int c = block * Cols + lane % tile;
    const int start = blockIdx.y * Rows, r = start + lane % tile;
    constexpr bool full_rows = M > 0 && M % Rows == 0;
    constexpr bool full_cols = ((Columns % Cols == 0) && ...);
    ProjectionAcc acc{}, acc_up{}, hi{}, hi_up{};
#pragma unroll 4
    for (int base = 0; base < K; base += stride) {
        int k = base + (tid / tile) * 8;
        // Stagger adjacent CTAs by a cache line for power-of-two row pitches.
        // Only rotate a complete K traversal: tail packets must stay masked.
        if constexpr (wide && K % stride == 0 && (K & (K - 1)) == 0)
            k = (k + unsigned(block) * 64) & (K - 1);
        if constexpr (tile == 16 && K % stride == 0) {
            k += (block % (K / stride)) * stride;
            if (k >= K) k -= K;
        }
        const bool valid = K % stride == 0 || k < K;
        const int64_t wi = int64_t(c) * K + k;
        auto weight = [](const T* p) {
            // Adjacent row tiles can hit the same weight cache lines.
            if constexpr (tile == 16) return load_projection(p);
            else return load_weight(p);
        };
        auto a = valid && (full_rows || r < rows) ? load_projection(x + int64_t(r)*K + k) : ProjectionPack{};
        auto b = valid && (full_cols || c < n) ? weight(w + wi) : ProjectionPack{};
        ProjectionPack u{}, a_hi{};
        if constexpr (wide) {
            if (valid && (full_cols || c + 4 < n)) u = load_weight(w + wi + 4*int64_t(K));
        } else if constexpr (gate) {
            if (valid && (full_cols || c < n)) u = weight(up + wi);
        }
        if constexpr (tall) {
            if (valid && (full_rows || r + tile < rows)) a_hi = load_projection(x + int64_t(r+tile)*K + k);
        }
        acc = multiply_pack<T,tile>(a, b, acc);
        if constexpr (gate || wide) acc_up = multiply_pack<T,tile>(a, u, acc_up);
        if constexpr (tall) {
            hi = multiply_pack<T,tile>(a_hi, b, hi);
            if constexpr (gate || wide) hi_up = multiply_pack<T,tile>(a_hi, u, hi_up);
        }
    }
    if constexpr (tile == 16) {
        // Keep both row fragments in registers across K. Each weight packet
        // feeds up to 32 requests; only the final split-K sums touch LDS.
        constexpr int parts = tall ? 2 : 1;
        ProjectionAcc dots[2][2] = {{acc, acc_up}, {hi, hi_up}};
        if constexpr (Waves > 1) {
            __shared__ ProjectionAcc partial[Waves][parts][gate ? 2 : 1][64];
#pragma unroll
            for (int p = 0; p < parts; ++p) {
#pragma unroll
                for (int j = 0; j < (gate ? 2 : 1); ++j)
                    partial[wave][p][j][lane] = dots[p][j];
            }
            __syncthreads();
            if (wave) return;
#pragma unroll
            for (int wv = 1; wv < Waves; ++wv) {
#pragma unroll
                for (int p = 0; p < parts; ++p) {
#pragma unroll
                    for (int j = 0; j < (gate ? 2 : 1); ++j)
                        dots[p][j] += partial[wv][p][j][lane];
                }
            }
        }
        if (c >= n) return;
#pragma unroll
        for (int p = 0; p < parts; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = start + p * 16 + lane / 16 * 4 + i;
                if (full_rows || row < rows)
                    projection_store<T,A>(out, int64_t(row)*n + c, c, dots[p][0][i], dots[p][1][i],
                                          bias, up_bias, residual);
            }
        }
    } else {
        constexpr int lanes = Rows * Cols;
        auto fold = [&](ProjectionAcc lo, ProjectionAcc upper) {
            float a = scatter4(lo, lane);
            if constexpr (tall) return exchange(a, scatter4(upper, lane), 16, lane);
            else return a + __shfl_xor(a, 32);
        };
        float v = fold(acc, hi);
        constexpr int bit = tall ? 32 : 16;
        if constexpr (wide) {
            acc[0] = exchange(v, fold(acc_up, hi_up), bit, lane);
        } else {
            acc[0] = v + __shfl_xor(v, bit);
            if constexpr (gate) {
                float u = fold(acc_up, hi_up);
                acc_up[0] = u + __shfl_xor(u, bit);
            }
        }
        if constexpr (Waves > 1) {
            __shared__ float partial[Waves][gate ? 2 : 1][lanes];
            if (lane < lanes) {
                partial[wave][0][lane] = acc[0];
                if constexpr (gate) partial[wave][1][lane] = acc_up[0];
            }
            __syncthreads();
            if (wave || lane >= lanes) return;
#pragma unroll
            for (int j = 1; j < Waves; ++j) {
                acc[0] += partial[j][0][lane];
                if constexpr (gate) acc_up[0] += partial[j][1][lane];
            }
        }
        const int col = c + (wide ? lane / (4 * Rows) * 4 : 0);
        const int row = start + (lane / tile) % Rows;
        if (lane < lanes && col < n && row < rows)
            projection_store<T,A>(out, int64_t(row)*n + col, col, acc[0], acc_up[0], bias, up_bias, residual);
    }
#endif
}

#if defined(__gfx942__)
template<class T>
__device__ __forceinline__ float projection_dot8(ProjectionPack x, ProjectionPack w, float v) {
    if constexpr (std::is_same_v<T, f16>) {
        using pair = _Float16 __attribute__((ext_vector_type(2)));
        // Bit-casting a temporary vector subscript can lower to pair 0
        // four times on ROCm. Reinterpret the entire packet first.
        pair a[4], b[4];
        __builtin_memcpy(a, &x, sizeof(a));
        __builtin_memcpy(b, &w, sizeof(b));
#pragma unroll
        for (int i = 0; i < 4; ++i) v = __builtin_amdgcn_fdot2(a[i], b[i], v, false);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = __uint_as_float(uint32_t(x[i]) << 16);
            float b = __uint_as_float(uint32_t(w[i]) << 16);
            v = fmaf(a, b, v);
        }
    }
    return v;
}

template<class T, Act A, int K, int Width, bool Pair, bool Aligned = true>
__device__ __forceinline__ void vector_dots(const T* x, const T* w, const T* up, int col,
                                            float& sum, float& second) {
    const int lane = threadIdx.x % Width;
    // Two dense rows can share W registers, just as gate and up share X.
    sum = second = 0.f;
    // Keep independent 16-byte loads in flight. Unrolling a scalar loop
    // alone lets LLVM serialize each packet behind the previous dot.
    constexpr int step = Width * 8;
    constexpr int depth = K % (4 * step) == 0 ? 4 : K % (2 * step) == 0 ? 2 : 1;
#pragma unroll 1
    for (int base = lane * 8; base < K; base += step * depth) {
        ProjectionPack a[depth], b[depth], u[depth];
#pragma unroll
        for (int i = 0; i < depth; ++i) {
            const int k = base + i * step;
            const int64_t index = int64_t(col) * K + k;
            if constexpr (Aligned) {
                b[i] = load_weight(w + index);
                a[i] = load_projection(x + k);
            } else {
                b[i] = load_packet<ProjectionPack>(w + index);
                a[i] = load_packet<ProjectionPack>(x + k);
            }
            if constexpr (gated<A>) u[i] = load_weight(up + index);
            if constexpr (Pair) u[i] = load_projection(x + K + k);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < depth; ++i) {
            sum = projection_dot8<T>(a[i], b[i], sum);
            if constexpr (gated<A>) second = projection_dot8<T>(a[i], u[i], second);
            if constexpr (Pair) second = projection_dot8<T>(u[i], b[i], second);
        }
    }
    sum = reduce16(sum);
    if constexpr (gated<A> || Pair) second = reduce16(second);
#pragma unroll
    for (int d = 16; d < Width; d *= 2) {
        sum += __shfl_xor(sum, d, Width);
        if constexpr (gated<A> || Pair) second += __shfl_xor(second, d, Width);
    }
}
#endif

template<class T, Act A, int K, int Width, bool Routed, bool Pair, int... Columns>
__global__ void projection_vector(ProjectionGroup<T, Columns...> projections, const T* x,
        const T* up, const T* up_bias, const T* residual, const int64_t* ids,
        int experts, int repeat) {
#if defined(__gfx942__)
    constexpr int tile = 256 / Width;
    static_assert(!Pair || (!Routed && !gated<A>));
    int block = blockIdx.x, n;
    auto [out, w, bias] = projections.template select<tile>(block, n);
    int col = block * tile + threadIdx.x / Width;
    if (col >= n) return;
    int64_t row = Pair ? 0 : blockIdx.y;
    if constexpr (Routed) {
        const int64_t expert = checked_index(ids[row], experts, true);
        int64_t offset = expert * (gated<A> ? 2 : 1) * n * K;
        w += offset;
        if constexpr (gated<A>) up += offset;
        x += row / repeat * K;
    } else {
        x += row * K;
    }
    float sum, second;
    vector_dots<T,A,K,Width,Pair>(x, w, up, col, sum, second);
    if (!(threadIdx.x % Width)) {
        projection_store<T,A>(out, row*n + col, col, sum, second, bias, up_bias, residual);
        if constexpr (Pair)
            projection_store<T,A>(out, int64_t(n) + col, col, second, 0.f, bias, nullptr, residual);
    }
#endif
}

template<int Width, int K, Act A, bool Routed, bool Pair, class T, int... Columns>
inline void vector_launch(ProjectionGroup<T, Columns...> projections, const T* x,
        const T* up, const T* up_bias, const T* residual, const int64_t* ids,
        int experts, int repeat, int rows, hipStream_t stream) {
    constexpr int blocks = ((1 + (Columns-1)/(256/Width)) + ...);
    projection_vector<T,A,K,Width,Routed,Pair><<<dim3(blocks,Pair ? 1 : rows),256,0,stream>>>(
        projections, x, up, up_bias, residual, ids, experts, repeat);
}

// Host schedule ID: MMNNWW for a matrix block, lane count for a vector
// dot, or 02WW for two rows sharing the same vector weight loads.
template<int Width>
constexpr int paired = 200 + Width;
template<int Rows, int Cols, int Waves>
constexpr int mfma = Rows * 10000 + Cols * 100 + Waves;

template<int... Modes, class Launch>
inline hipError_t choose_projection(int* slot, hipStream_t stream, Launch launch) {
    constexpr int modes[] = {Modes...};
    return tune(modes, slot, stream, [&](int mode) {
        ((mode == Modes && (launch(std::integral_constant<int, Modes>{}), true)) || ...);
        return hipGetLastError();
    });
}

template<class T, Act A, int K, int M, bool Routed, int... Columns>
inline hipError_t tuned_project(ProjectionGroup<T, Columns...> group, const T* x,
        const T* up, const T* up_bias, const T* residual, const int64_t* ids, int experts,
        int repeat, int rows, int* choices, hipStream_t stream) {
    // Dynamo guards strides, not the alignment of a live storage offset.
    uintptr_t alignment = uintptr_t(x) | uintptr_t(up);
    for (const auto& head : group.heads) alignment |= uintptr_t(head.w);
    if ((alignment & 15) || rows > 64) {
        project<T,A,K>(group, x, up, up_bias, residual, ids, experts, repeat, rows, stream);
        return hipGetLastError();
    }
    int* slot = row_choice(choices, rows);
    auto launch = [&](auto mode) {
        constexpr int height = decltype(mode)::value / 10000;
        constexpr int cols = decltype(mode)::value / 100 % 100;
        constexpr int width = decltype(mode)::value % 100;
        if constexpr (height == 0) {
            vector_launch<width,K,A,Routed,cols == 2>(group,x,up,up_bias,residual,ids,experts,repeat,rows,stream);
        } else {
            constexpr int blocks = ((1 + (Columns-1)/cols) + ...);
            dim3 grid(blocks, (rows + height - 1) / height);
            projection_split<T,A,K,height,cols,width,M><<<grid,64*width,0,stream>>>(
                group, x, up, up_bias, residual, rows);
        }
    };
    if constexpr (Routed) {
        // Different experts need different W pointers, even in adjacent rows.
        return choose_projection<64,32,16>(slot, stream, launch);
    } else {
        // A symbolic M uses the same code object, with independent winners per
        // row count. For a fixed M, dead families are not instantiated.
        if constexpr (M <= 1) {
            if (rows == 1) {
                if constexpr (K < 512) return choose_projection<16,32,mfma<4,4,1>>(slot, stream, launch);
                else if constexpr (K >= 4096 && !gated<A>)
                    return choose_projection<64,mfma<4,4,8>,mfma<4,8,16>>(slot, stream, launch);
                else return choose_projection<64,32,mfma<4,4,8>>(slot, stream, launch);
            }
        }
        if constexpr ((M == 0 || M == 2) && !gated<A> && K >= 512) {
            if (rows == 2)
                return choose_projection<paired<64>,paired<32>,mfma<4,8,8>>(slot, stream, launch);
        }
        if constexpr (M == 0 || (M > 1 && M <= 4)) {
            if (rows <= 4) {
                if constexpr (K < 1024)
                    return choose_projection<mfma<4,4,2>,mfma<4,4,1>,32>(slot, stream, launch);
                else if constexpr (gated<A>)
                    return choose_projection<mfma<4,4,8>,mfma<4,4,4>,mfma<4,4,2>>(slot, stream, launch);
                else if constexpr (K >= 4096)
                    return choose_projection<mfma<4,8,16>,mfma<4,8,8>,mfma<4,4,8>>(slot, stream, launch);
                else return choose_projection<mfma<4,4,8>,mfma<4,8,8>,mfma<4,4,4>>(slot, stream, launch);
            }
        }
        if constexpr (M == 0 || (M > 4 && M <= 8)) {
            if (rows <= 8) {
                if constexpr (gated<A> || K < 1024)
                    return choose_projection<mfma<8,4,8>,mfma<8,4,4>,mfma<8,4,2>>(slot, stream, launch);
                else return choose_projection<mfma<8,8,16>,mfma<8,8,8>,mfma<8,4,8>>(slot, stream, launch);
            }
        }
        if constexpr (M == 0 || M > 8) {
            if constexpr (gated<A>)
                return choose_projection<mfma<16,16,4>,mfma<16,16,8>,mfma<16,16,16>>(slot, stream, launch);
            if constexpr ((M == 0 || M > 16) && (Columns + ...) >= 4096) {
                if (rows > 16)
                    return choose_projection<mfma<32,16,8>,mfma<32,16,4>,mfma<32,16,16>,
                                             mfma<16,16,4>,mfma<16,16,16>>(slot, stream, launch);
            }
            return choose_projection<mfma<16,16,16>,mfma<16,16,8>,mfma<16,16,4>>(slot, stream, launch);
        }
        return hipErrorInvalidValue;
    }
}
