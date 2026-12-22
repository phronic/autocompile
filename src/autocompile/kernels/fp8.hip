// Portable decoder for the two *distinct* E4M3 encodings.
template<bool Fnuz>
__device__ __forceinline__ float fp8_value(uint8_t byte) {
    unsigned mag = byte & 127u, exp = mag >> 3, mant = mag & 7u;
    if (Fnuz ? byte == 128 : mag == 127) return __uint_as_float(0x7fc00000);
    unsigned bits = exp ? ((exp + (Fnuz ? 119 : 120)) << 23) | (mant << 20)
                        : __float_as_uint(mant * (Fnuz ? 0x1p-10f : 0x1p-9f));
    return __uint_as_float(bits | (unsigned(byte & 128u) << 24));
}

#if defined(__gfx942__)
// MI300 reads FNUZ. All finite FN magnitudes have exactly twice their
// FNUZ value. Map FN's signed zeros to zero and both NaNs to 0x80 using
// four independent byte operations (no carry can escape a seven-bit lane).
__device__ __forceinline__ uint32_t fn_to_fnuz(uint32_t bits) {
    uint32_t mag = bits & 0x7f7f7f7fu;
    uint32_t special = (mag + 0x01010101u) & 0x80808080u;
    uint32_t sign = (bits & 0x80808080u) & (mag + 0x7f7f7f7fu);
    return (mag ^ (special - (special >> 7))) | sign | special;
}

using Fp8Packet = uint32_t __attribute__((ext_vector_type(2), may_alias));

// Single-row projections consume each weight exactly once. Stream the
// matrix past the cache but leave room for the reused activations/scales.
__device__ __forceinline__ Fp8Packet stream_fp8(const uint8_t* src) {
    if (!(uintptr_t(src) & (alignof(Fp8Packet) - 1)))
        return __builtin_nontemporal_load(reinterpret_cast<const Fp8Packet*>(src));
    return load_packet<Fp8Packet>(src);
}

template<bool Fnuz>
__device__ __forceinline__ ProjectionPack fp8_weight8(Fp8Packet words, float scale) {
    ProjectionPack out;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned bits = Fnuz ? words[i] : fn_to_fnuz(words[i]);
        auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(bits, false);
        auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(bits, true);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = (j < 2 ? lo : hi)[j&1];
            if constexpr (!Fnuz) v += v;
            // Match the reference's BF16 rounding before the dot.
            out[4*i+j] = __builtin_bit_cast(short, static_cast<__bf16>(v * scale));
        }
    }
    return out;
}
#endif

// Long prompts amortize one linear pass over the packed weights.
template<int K, int N, int BlockN, bool Fnuz>
__global__ void unpack_kernel(bf16* out, const uint8_t* w, const float* scale) {
    constexpr int64_t count = int64_t(K)*N;
    int64_t i = (int64_t(blockIdx.x)*blockDim.x + threadIdx.x)*8;
    if (i >= count) return;
    float s = scale[i / (K*int64_t(BlockN)) * (K/128) + i % K / 128];
#if defined(__gfx942__)
    auto packet = fp8_weight8<Fnuz>(load_packet<Fp8Packet>(w+i), s);
    __builtin_memcpy(out+i, &packet, sizeof(packet));
#else
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[i+j] = bf16(fp8_value<Fnuz>(w[i+j])*s);
#endif
}

template<int K, int N, int BlockN, bool Fnuz>
inline void fp8_unpack(bf16* out, const uint8_t* w, const float* scale, hipStream_t stream) {
    unpack_kernel<K,N,BlockN,Fnuz><<<(int64_t(K)*N+2047)/2048,256,0,stream>>>(out,w,scale);
}

struct PlainOutput {};

template<int Heads, int KV, int D, int DV, int R>
struct RotaryCache {
    bf16 *key, *value;
    const int64_t* ids;
    const bf16 *cos, *sin;
    int64_t capacity;
    float factor;
    static constexpr int q = Heads * D, qk = q + KV * D;

    // Reorder the weight rows on load, not in the checkpoint. Neighboring
    // accumulator lanes then have the two halves of a rotary pair.
    __device__ int column(int c) const {
        int j = c % D;
        return c < qk && j < R ? c - j + j / 2 + (j & 1) * (R / 2) : c;
    }

    template<int Xor>
    __device__ void store(bf16* out, int64_t row, int c, float dot) const {
        float x = float(bf16(dot));
        if (c < qk && c % D < R) {
            int j = c % D;
            float other = __shfl_xor(x, Xor, 64);
            float a = float(bf16(x * float(cos[row*R + j])));
            float b = float(bf16((j < R/2 ? -other : other) * float(sin[row*R + j])));
            x = a + b;
        }
        if (c < q) {
            out[row*q + c] = bf16(x);
        } else if (key) {
            int64_t pos = checked_index(ids[row], capacity, false);
            if (c < qk) key[pos*KV*D + c-q] = bf16(x);
            else value[pos*KV*DV + c-qk] = bf16(x * factor);
        }
    }
};

template<int K, int N, int BlockN, bool Fnuz, bool Gate, int Rows, int Cols, int Waves, class Output>
__global__ __launch_bounds__(Waves*64) void fp8_tiles(bf16* y, const bf16* x,
        const uint8_t* w, const float* scale, const uint8_t* u, const float* uscale, int rows, Output output) {
    constexpr bool cache = !std::is_same_v<Output, PlainOutput>;
    constexpr int blocks_k = K / 128;
    constexpr Act act = Gate ? Act::SwiGLU : Act::Linear;
    int64_t r0 = (blockIdx.y + int64_t(gridDim.y)*blockIdx.z) * Rows;
    if (r0 >= rows) return;
    int c0 = int(blockIdx.x) * Cols;
#if defined(__gfx942__)
    constexpr int Tile = Cols == 4 ? 4 : 16, parts = Rows / Tile;
    constexpr bool wide = Cols == 32, pair = Gate || wide;
    static_assert(!wide || !Gate);
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int c = c0 + lane % Tile, other = c + (wide ? Tile : 0);
    if constexpr (cache) {
        c = output.column(c);
        other = output.column(other);
    }
    const int64_t r = r0 + lane % Tile;
    if constexpr (wide) { u = w; uscale = scale; }
    constexpr int packs = Tile == 4 ? 1 : 2;
    using Packet = unsigned __attribute__((ext_vector_type(2*packs)));
    ProjectionAcc acc[parts]{}, up[parts]{};
#pragma unroll 2
    for (int index = wave; index < blocks_k; index += Waves) {
        int block = Tile == 4 ? index : (index + blockIdx.x) % blocks_k;
        float s = c < N ? scale[int64_t(c / BlockN)*blocks_k + block] : 0.f, su = 0.f;
        if constexpr (pair) su = other < N ? uscale[int64_t(other / BlockN)*blocks_k + block] : 0.f;
        // Load two consecutive fragments per lane. A second column fragment
        // can reuse X for another 16 outputs or for the paired up projection.
#pragma unroll
        for (int offset = 0; offset < 128; offset += 64/Tile*8*packs) {
            int k = block*128 + offset + (lane / Tile)*8*packs;
            Packet bits = c < N ? load_packet<Packet>(w + int64_t(c)*K + k) : Packet{}, second{};
            if constexpr (pair) {
                if (other < N) second = load_packet<Packet>(u + int64_t(other)*K + k);
            }
#pragma unroll
            for (int j = 0; j < packs; ++j) {
                auto b = fp8_weight8<Fnuz>(Fp8Packet{bits[2*j],bits[2*j+1]}, s);
                ProjectionPack bu{};
                if constexpr (pair) bu = fp8_weight8<Fnuz>(Fp8Packet{second[2*j],second[2*j+1]}, su);
#pragma unroll
                for (int p = 0; p < parts; ++p) {
                    int64_t row = r + p*Tile;
                    auto a = row < rows ? load_packet<ProjectionPack>(x + row*K + k + j*8) : ProjectionPack{};
                    acc[p] = multiply_pack<bf16,Tile>(a, b, acc[p]);
                    if constexpr (pair) up[p] = multiply_pack<bf16,Tile>(a, bu, up[p]);
                }
            }
        }
    }
    constexpr int items = Tile == 4 ? 1 : 4, lanes = Tile*Tile/items;
    if constexpr (Tile == 4) {
        // Sixteen independent 4x4 products are partials over K.
        auto fold = [&](ProjectionAcc v) {
            float p = scatter4(v, lane);
            p += __shfl_xor(p, 32);
            return p + __shfl_xor(p, 16);
        };
        acc[0][0] = fold(acc[0]);
        if constexpr (Gate) up[0][0] = fold(up[0]);
    }
    if constexpr (Waves > 1) {
        __shared__ ProjectionAcc partial[Waves][parts][pair ? 2 : 1][lanes];
        if (lane < lanes) {
#pragma unroll
            for (int p = 0; p < parts; ++p) {
                partial[wave][p][0][lane] = acc[p];
                if constexpr (pair) partial[wave][p][1][lane] = up[p];
            }
        }
        __syncthreads();
        if (wave) return;
        if (lane < lanes) {
#pragma unroll
            for (int j = 1; j < Waves; ++j) {
#pragma unroll
                for (int p = 0; p < parts; ++p) {
                    acc[p] += partial[j][p][0][lane];
                    if constexpr (pair) up[p] += partial[j][p][1][lane];
                }
            }
        }
    }
    if (lane >= lanes || c >= N) return;
#pragma unroll
    for (int p = 0; p < parts; ++p) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            int64_t row = r0 + p*Tile + (lane / Tile)*items + i;
            if (row < rows) {
                if constexpr (cache) output.template store<1>(y, row, c, acc[p][i]);
                else projection_store<bf16,act>(y,row*N+c,c,acc[p][i],up[p][i],nullptr,nullptr,nullptr);
                if constexpr (wide) {
                    if (other < N) {
                        if constexpr (cache) output.template store<1>(y, row, other, up[p][i]);
                        else y[row*N + other] = bf16(up[p][i]);
                    }
                }
            }
        }
    }
#else
    constexpr int width = 16;
    int lane = threadIdx.x % width;
    for (int dot = threadIdx.x / width; dot < Rows*Cols; dot += Waves*64/width) {
        int64_t row = r0 + dot/Cols;
        int c = c0 + dot%Cols;
        if constexpr (cache) c = output.column(c);
        if (row >= rows || c >= N) continue;
        float sum = 0.f, up = 0.f;
        for (int block = 0; block < blocks_k; ++block) {
            int64_t si = int64_t(c/BlockN)*blocks_k + block;
            float s = scale[si], su = 0.f;
            if constexpr (Gate) su = uscale[si];
#pragma unroll
            for (int j = 0; j < 128; j += width) {
                int k = block*128 + j + lane;
                int64_t wi = int64_t(c)*K+k;
                float a = float(x[row*K+k]);
                sum = fmaf(a,float(bf16(fp8_value<Fnuz>(w[wi])*s)),sum);
                if constexpr (Gate) up = fmaf(a,float(bf16(fp8_value<Fnuz>(u[wi])*su)),up);
            }
        }
        sum = reduce16(sum);
        if constexpr (Gate) up = reduce16(up);
        if (!lane) {
            if constexpr (cache) output.template store<width>(y, row, c, sum);
            else projection_store<bf16,act>(y,row*N+c,c,sum,up,nullptr,nullptr,nullptr);
        }
    }
#endif
}

// For one row, a wave can spend all its lanes on the reduction instead
// of filling three unused rows of a matrix instruction. Load consecutive
// packets for one output and share the activation across both gate dots.
template<int K, int N, int BlockN, bool Fnuz, bool Gate, int Width, class Output>
__global__ void fp8_vector(bf16* y, const bf16* x, const uint8_t* w, const float* scale,
                           const uint8_t* u, const float* uscale, Output output) {
#if defined(__gfx942__)
    constexpr bool cache = !std::is_same_v<Output,PlainOutput>;
    constexpr int step = 8 * Width, columns = 256 / Width;
    constexpr int depth = K % (4*step) == 0 ? 4 : K % (2*step) == 0 ? 2 : 1;
    static_assert(K % step == 0);
    const int first = blockIdx.x * columns, sub = threadIdx.x / Width;
    const int lane = threadIdx.x % Width;
    int c = first + sub;
    if constexpr (cache) c = output.column(c);
    float sum = 0.f, up = 0.f;
    if (c < N) {
        int64_t si = int64_t(c / BlockN) * (K / 128);
        #pragma unroll 1
        for (int base = lane * 8; base < K; base += step * depth) {
            ProjectionPack a[depth];
            Fp8Packet b[depth], g[depth];
            float s[depth], su[depth];
            #pragma unroll
            for (int i = 0; i < depth; ++i) {
                const int k = base + i * step;
                const int64_t off = int64_t(c) * K + k;
                a[i] = load_packet<ProjectionPack>(x + k);
                b[i] = stream_fp8(w + off);
                s[i] = scale[si + k/128];
                if constexpr (Gate) {
                    g[i] = stream_fp8(u + off);
                    su[i] = uscale[si + k/128];
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < depth; ++i) {
                sum = projection_dot8<bf16>(a[i], fp8_weight8<Fnuz>(b[i], s[i]), sum);
                if constexpr (Gate)
                    up = projection_dot8<bf16>(a[i], fp8_weight8<Fnuz>(g[i], su[i]), up);
            }
        }
        sum = reduce16(sum);
        if constexpr (Gate) up = reduce16(up);
        #pragma unroll
        for (int d = 16; d < Width; d *= 2) {
            sum += __shfl_xor(sum, d, Width);
            if constexpr (Gate) up += __shfl_xor(up, d, Width);
        }
    }
    if constexpr (cache) {
        // Reunite the two adjacent rotary columns computed by separate waves.
        __shared__ float dots[columns];
        if (!lane) dots[sub] = sum;
        __syncthreads();
        if (threadIdx.x < columns && first + threadIdx.x < N)
            output.template store<1>(y, 0, output.column(first + threadIdx.x), dots[threadIdx.x]);
    } else if (!lane && c < N) {
        projection_store<bf16,Gate ? Act::SwiGLU : Act::Linear>(y, c, c, sum, up, nullptr, nullptr, nullptr);
    }
#endif
}

template<int K, int N, int BlockN, int BlockK, bool Fnuz, bool Gate, bool Vector, class Output>
inline hipError_t fp8_linear(bf16* y, const bf16* x, const uint8_t* w, const float* scale,
        const uint8_t* u, const float* uscale, int rows, int* choices, Output output, hipStream_t stream) {
    static_assert(K > 0 && K % 128 == 0 && N > 0 && BlockK == 128 && (BlockN == 1 || BlockN == 128));
    if (rows <= 0) return rows == 0 ? hipSuccess : hipErrorInvalidValue;
    int* slot = row_choice(choices, rows);
    auto run = [&](Output epilogue) {
        auto launch = [&](auto mode) {
            constexpr int height = decltype(mode)::value / 10000, size = decltype(mode)::value % 100;
            if constexpr (height) {
                constexpr int tile = decltype(mode)::value / 100 % 100;
                int tiles = 1 + (rows-1)/height, ny = tiles < 65535 ? tiles : 65535;
                dim3 grid(1 + (N-1)/tile, ny, 1 + (tiles-1)/ny);
                fp8_tiles<K,N,BlockN,Fnuz,Gate,height,tile,size><<<grid,size*64,0,stream>>>(
                    y,x,w,scale,u,uscale,rows,epilogue);
            } else {
                fp8_vector<K,N,BlockN,Fnuz,Gate,size><<<1+(N-1)/(256/size),256,0,stream>>>(
                    y,x,w,scale,u,uscale,epilogue);
            }
        };
        if constexpr (Vector && K % 512 == 0) {
            if (rows == 1)
                return choose_projection<mfma<4,4,8>,64,32,mfma<4,4,4>>(slot,stream,launch);
        }
        if (rows <= 4) return choose_projection<mfma<4,4,4>,mfma<4,4,1>,mfma<4,4,8>>(slot,stream,launch);
        if constexpr (Vector && !Gate && N >= 1024) {
            if (rows > 16)
                return choose_projection<mfma<32,32,8>,mfma<16,32,8>,mfma<32,16,8>>(slot,stream,launch);
            return choose_projection<mfma<16,32,8>,mfma<16,16,4>,mfma<16,16,8>>(slot,stream,launch);
        } else if constexpr (Vector) {
            if (rows > 16)
                return choose_projection<mfma<32,16,4>,mfma<32,16,8>,mfma<16,16,4>>(slot,stream,launch);
        }
        return choose_projection<mfma<16,16,4>,mfma<16,16,1>,mfma<16,16,8>>(slot,stream,launch);
    };
    if constexpr (!std::is_same_v<Output,PlainOutput>) {
        // The probe writes only the private query result, never the user's
        // KV cache. Capture only launches the already chosen schedule.
        if (slot && !__atomic_load_n(slot, __ATOMIC_RELAXED)) {
            hipStreamCaptureStatus status;
            if (auto e = hipStreamIsCapturing(stream, &status)) return e;
            if (status == hipStreamCaptureStatusNone) {
                auto probe = output;
                probe.key = nullptr;
                if (auto e = run(probe)) return e;
            }
        }
    }
    return run(output);
}
