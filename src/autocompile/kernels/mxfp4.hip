} // namespace autocompile
#include <hip/hip_cooperative_groups.h>
namespace autocompile {

namespace mx4 {
constexpr int threads = 256;
struct Args {
    bf16* out;
    const bf16 *x, *router;
    const float* correction;
    const uint8_t *gu, *gs, *down, *ds;
    float* scores;
    int64_t* ids;
    float* probs;
    bf16 *act, *part;
    int rows;
    const bf16 *residual, *norm;
    bf16* skip;
    float eps;
};

__device__ __forceinline__ float scale(uint8_t s) {
    // E8M0 has no zero or infinity; exponent zero means 2^-127.
    return __uint_as_float(s == 0 ? 0x00400000u : s == 255 ? 0x7fc00000u : unsigned(s) << 23);
}

__device__ __forceinline__ float weight(unsigned nibble, float factor) {
    // Integer lookup of twice the magnitude: {0,1,2,3,4,6,8,12}.
    unsigned mag = (0xc8643210u >> ((nibble & 7) * 4)) & 15;
    float half_mag = float(mag) * 0.5f;
    return ((nibble & 8) ? -half_mag : half_mag) * factor;
}

using Inputs = uint32_t __attribute__((ext_vector_type(4)));

#if defined(__gfx942__)
__device__ __forceinline__ unsigned fp8x4(unsigned bits) {
    // Four parallel E2M1 -> E4M3FNUZ lookups. Suppress the sign on
    // magnitude zero: unlike E2M1, FNUZ encodes 0x80 as NaN.
    unsigned mag = __builtin_amdgcn_perm(0x54504c48u, 0x44403800u, bits & 0x07070707u);
    return mag | (((bits & 0x08080808u) << 4) & (mag + 0x7f7f7f7fu));
}
#endif

__device__ __forceinline__ float dot8(Inputs x, unsigned w, float f, float a) {
#if defined(__gfx942__)
    unsigned ev = fp8x4(w), od = fp8x4(w >> 4);
    auto e0 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, false);
    auto e1 = __builtin_amdgcn_cvt_pk_f32_fp8(ev, true);
    auto o0 = __builtin_amdgcn_cvt_pk_f32_fp8(od, false);
    auto o1 = __builtin_amdgcn_cvt_pk_f32_fp8(od, true);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lo = __uint_as_float(x[i] << 16);
        float hi = __uint_as_float(x[i] & 0xffff0000u);
        a = fmaf(lo, (i < 2 ? e0 : e1)[i&1] * f, a);
        a = fmaf(hi, (i < 2 ? o0 : o1)[i&1] * f, a);
    }
#else
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float z = __uint_as_float((x[j / 2] >> ((j & 1) * 16)) << 16);
        a = fmaf(z, weight(w >> (4 * j), f), a);
    }
#endif
    return a;
}

template<int K, bool Pair>
constexpr int width = K < 1024 ? 16 : Pair ? 64 : 32;

// Split long dots across an entire wave. Stage independent packets before
// arithmetic to overlap reads of both expert matrices with activation reuse.
template<int K, bool Pair>
__device__ __forceinline__ void dot(const bf16* x, const uint8_t* w, const uint8_t* s,
        int other, float& a, float& b) {
    constexpr int lanes = width<K,Pair>, step = lanes * 8;
    constexpr int depth = K % (4*step) == 0 ? 4 : K % (2*step) == 0 ? 2 : 1;
    a = b = 0.f;
    #pragma unroll 1
    for (int base = (threadIdx.x % lanes) * 8; base < K; base += step * depth) {
        Inputs v[depth];
        unsigned wa[depth], wb[depth];
        uint8_t sa[depth], sb[depth];
        #pragma unroll
        for (int i = 0; i < depth; ++i) {
            int k = base + i*step;
            v[i] = load_packet<Inputs>(x + k);
            wa[i] = load_packet<unsigned>(w + k/2);
            sa[i] = s[k/32];
            if constexpr (Pair) {
                wb[i] = load_packet<unsigned>(w + int64_t(other)*(K/2) + k/2);
                sb[i] = s[int64_t(other)*(K/32) + k/32];
            }
        }
#if defined(__gfx942__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        #pragma unroll
        for (int i = 0; i < depth; ++i) {
            a = dot8(v[i], wa[i], scale(sa[i]), a);
            if constexpr (Pair) b = dot8(v[i], wb[i], scale(sb[i]), b);
        }
    }
    a = reduce16(a);
    if constexpr (Pair) b = reduce16(b);
    #pragma unroll
    for (int d = 16; d < lanes; d *= 2) {
        a += __shfl_xor(a, d, lanes);
        if constexpr (Pair) b += __shfl_xor(b, d, lanes);
    }
}

__device__ __forceinline__ bf16 gate_product(float a, float b) {
    a = float(bf16(a));
    return bf16(float(bf16(a / (1.f + expf(-a)))) * float(bf16(b)));
}

// For a single row, consume a full 32-element E8M0 group per lane.
// Each 16-byte matrix fetch needs just one exponent. The wave loads
// each activation block once for both the gate and up projection.
template<int H, int I>
__global__ __launch_bounds__(128) void gate_row(Args p) {
    static_assert(H % 2048 == 0 && I % 2 == 0);
    int n = blockIdx.x * 2 + threadIdx.x / 64;
    int64_t row = p.ids[n/I] * (2LL*I) + n%I;
    auto w = p.gu + row*(H/2), s = p.gs + row*(H/32);
    float a = 0.f, b = 0.f;
    #pragma unroll 1
    for (int k = (threadIdx.x % 64) * 32; k < H; k += 64*32) {
        Inputs wa = load_packet<Inputs>(w + k/2);
        Inputs wb = load_packet<Inputs>(w + int64_t(I)*(H/2) + k/2);
        float sa = scale(s[k/32]), sb = scale(s[int64_t(I)*(H/32) + k/32]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Inputs v = load_packet<Inputs>(p.x + k + j*8);
            a = dot8(v, wa[j], sa, a);
            b = dot8(v, wb[j], sb, b);
        }
    }
    a = reduce16(a);
    b = reduce16(b);
    #pragma unroll
    for (int d = 16; d < 64; d *= 2) {
        a += __shfl_xor(a, d);
        b += __shfl_xor(b, d);
    }
    if (!(threadIdx.x % 64)) p.act[n] = gate_product(a, b);
}

template<int K, int N, int E, int Top, bool Repeat, bool Pair, bool External = false>
__device__ __forceinline__ void indexed_dots(bf16* out, const bf16* x, const uint8_t* w,
        const uint8_t* s, const int64_t* ids, int rows) {
    constexpr int lanes = width<K,Pair>;
    for (int64_t i = int64_t(blockIdx.x) * (threads / lanes) + threadIdx.x / lanes;
         i < int64_t(rows) * Top * N; i += gridDim.x * (threads / lanes)) {
        int64_t slot = i / N, expert = ids[slot];
        if constexpr (External) expert = checked_index(expert, E, false);
        int64_t row = expert * (Pair ? int64_t(2) * N : N) + i % N;
        float a, b;
        dot<K, Pair>(x + (Repeat ? slot / Top : slot) * K, w + row * (K / 2),
                     s + row * (K / 32), N, a, b);
        if (!(threadIdx.x % lanes)) {
            if constexpr (Pair) out[i] = gate_product(a, b);
            else out[i] = bf16(a);
        }
    }
}

template<int K, int N, int E, int Top, bool Repeat>
__global__ void projection(bf16* out, const bf16* x, const uint8_t* w,
        const uint8_t* s, const int64_t* ids, int rows) {
    indexed_dots<K,N,E,Top,Repeat,false,true>(out,x,w,s,ids,rows);
}

__device__ __forceinline__ unsigned rank_key(float v) {
    // Unsigned float order for top-k, treating both zeros as equal and
    // sorting NaNs above infinity as in a descending torch.topk.
    unsigned b = __float_as_uint(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    if (!(b & 0x7fffffffu)) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ unsigned wave_max(unsigned v) {
#if defined(__gfx942__)
    auto pair = [](unsigned x, auto mask) {
        return max(x, unsigned(__builtin_amdgcn_mov_dpp(int(x), decltype(mask)::value, 15, 15, true)));
    };
    v = pair(v, std::integral_constant<int, 0xb1>{});
    v = pair(v, std::integral_constant<int, 0x4e>{});
    v = pair(v, std::integral_constant<int, 0x124>{});
    v = pair(v, std::integral_constant<int, 0x128>{});
    v = max(v, __shfl_xor(v, 16));
    return max(v, __shfl_xor(v, 32));
#else
    #pragma unroll
    for (int d = 1; d < 64; d *= 2) v = max(v, __shfl_xor(v, d));
    return v;
#endif
}

template<int H, int I, int E, int Top, int Norm>
struct Plan {
    static constexpr int hidden = H, inter = I;
    static constexpr int64_t gate_blocks = int64_t(Top) * (I/2);
    static constexpr int lanes = width<I,false>;
    static constexpr bool fuse_down = !Norm && Top > 1 && threads % (lanes * Top) == 0;
    static constexpr int columns = threads / (lanes * Top);
    // Number of units is in blocks, waves, subgroups, or threads according
    // to the stage. The grid-stride loops allow *any* positive grid size.
    template<int Stage>
    static int blocks(int rows) {
        int64_t r = rows, n;
        if constexpr (Stage == 0) n = r * E;
        if constexpr (Stage == 1) n = (r + threads / 64 - 1) / (threads / 64);
        if constexpr (Stage == 2) n = 1 + (r * Top * I - 1) / (threads / width<H,true>);
        if constexpr (Stage == 3) n = 1 + (r * Top * H - 1) / (threads / width<I,false>);
        if constexpr (Stage == 4) n = Norm ? r : (r * H + threads - 1) / threads;
        if constexpr (Stage == 5) n = r * (H / columns);
        return int(n < 65535 ? n : 65535);
    }

    __device__ static void router(Args p) {
        __shared__ float partial[threads / 64];
        for (int64_t i = blockIdx.x; i < int64_t(p.rows) * E; i += gridDim.x) {
            float v = 0.f;
            const bf16* w = p.router + (i % E) * H;
            const bf16* x = p.x + (i / E) * H;
            #pragma unroll 4
            for (int k = threadIdx.x * 8; k < H; k += threads * 8) {
                Inputs a = load_packet<Inputs>(x+k), b = load_packet<Inputs>(w+k);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v = fmaf(__uint_as_float(a[j] << 16), __uint_as_float(b[j] << 16), v);
                    v = fmaf(__uint_as_float(a[j] & 0xffff0000u), __uint_as_float(b[j] & 0xffff0000u), v);
                }
            }
            v = reduce16(v);
            v += __shfl_xor(v, 16);
            v += __shfl_xor(v, 32);
            if (!(threadIdx.x & 63)) partial[threadIdx.x / 64] = v;
            __syncthreads();
            if (threadIdx.x == 0) {
                v = (partial[0] + partial[1]) + (partial[2] + partial[3]);
                p.scores[i] = 1.f / (1.f + expf(-v));
            }
            __syncthreads();
        }
    }

    __device__ static void select(Args p) {
        const int lane = threadIdx.x & 63;
        for (int64_t r = int64_t(blockIdx.x) * (threads / 64) + threadIdx.x / 64;
             r < p.rows; r += gridDim.x * (threads / 64)) {
            constexpr int slots = (E + 63) / 64;
            unsigned keys[slots];
            float scores[slots];
            #pragma unroll
            for (int j = 0; j < slots; ++j) {
                int e = lane * slots + j;
                scores[j] = e < E ? p.scores[r * E + e] : 0.f;
                keys[j] = e < E ? rank_key(scores[j] + p.correction[e]) : 0;
            }
            // Contiguous groups let the first set bit break ties by expert
            // index. Zero sorts before even -inf and marks a consumed slot.
            float sum = 0.f, mine = 0.f;
            int expert = 0;
            #pragma unroll 8
            for (int t = 0; t < Top; ++t) {
                unsigned best = keys[0];
                #pragma unroll
                for (int j = 1; j < slots; ++j) best = max(best, keys[j]);
                unsigned peak = wave_max(best);
                int winner = __ffsll(__ballot(peak == best)) - 1;
                int index = 0;
                #pragma unroll
                for (int j = slots - 1; j >= 0; --j)
                    if (keys[j] == best) index = j;
                // Retire the winner locally. The next round need not wait
                // for either shuffle, and all selected IDs store together.
                float value = 0.f;
                #pragma unroll
                for (int j = 0; j < slots; ++j) {
                    if (j == index) value = scores[j];
                    if (j == index && lane == winner) keys[j] = 0;
                }
                int id = winner * slots + __shfl(index, winner, 64);
                float prob = __shfl(value, winner, 64);
                sum += prob;
                if (lane == t) { expert = id; mine = prob; }
            }
            if (lane < Top) {
                p.ids[r * Top + lane] = expert;
                p.probs[r * Top + lane] = mine / (sum + 1.e-20f);
            }
        }
    }

    template<bool Gate>
    __device__ static void linear(Args p) {
        if constexpr (Gate)
            indexed_dots<H,I,E,Top,true,true>(p.act,p.x,p.gu,p.gs,p.ids,p.rows);
        else
            indexed_dots<I,H,E,Top,false,false>(p.part,p.act,p.down,p.ds,p.ids,p.rows);
    }

    // One workgroup owns a tile of output channels across *all* routes.
    // The first Cols threads receive the rounded results, ready for local
    // storage or direct publication into the collective's mailboxes.
    template<int Cols>
    __device__ static bf16 down_tile(Args p, int64_t row, int col) {
        __shared__ float partial[Top][Cols];
        int group = threadIdx.x / lanes;
        int route = group / Cols, j = group % Cols;
        int64_t slot = row*Top + route, index = p.ids[slot]*H + col;
        float a, b;
        dot<I,false>(p.act + slot*I, p.down + index*(I/2), p.ds + index*(I/32), 0, a, b);
        if (!(threadIdx.x % lanes)) partial[route][j] = p.probs[slot] * float(bf16(a));
        __syncthreads();
        float v = 0.f;
        if (threadIdx.x < Cols) {
            #pragma unroll
            for (int t = 0; t < Top; ++t) v += partial[t][threadIdx.x];
        }
        return bf16(v);
    }

    __device__ static void down_combine(Args p) {
        static_assert(fuse_down && H % columns == 0);
        for (int64_t tile = blockIdx.x; tile < int64_t(p.rows)*(H/columns); tile += gridDim.x) {
            int col = tile % (H/columns) * columns + (threadIdx.x / lanes) % columns;
            bf16 y = down_tile<columns>(p, tile / (H/columns), col);
            if (threadIdx.x < columns) p.out[tile*columns + threadIdx.x] = y;
            __syncthreads();
        }
    }

    __device__ static bf16 mix(Args p, int64_t row, int c) {
        float v = 0.f;
        #pragma unroll
        for (int t = 0; t < Top; ++t) {
            int64_t slot = row * Top + t;
            v += p.probs[slot] * float(p.part[slot * H + c]);
        }
        return bf16(v);
    }

    __device__ static void combine(Args p) {
        if constexpr (Norm == 0) {
            for (int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x;
                 i < int64_t(p.rows) * H; i += gridDim.x * threads)
                p.out[i] = mix(p, i / H, i % H);
        } else {
            // Carry the sum into the next layer in registers. Both rounding
            // points and the next residual branch remain observable.
            __shared__ float stats[threads/64];
            constexpr int count = (H+threads-1)/threads;
            for (int64_t r = blockIdx.x; r < p.rows; r += gridDim.x) {
                bf16 raw[count];
                float ss = 0.f;
                #pragma unroll
                for (int j = 0; j < count; ++j) {
                    int c = threadIdx.x + j*threads;
                    if (c < H) {
                        raw[j] = bf16(float(mix(p, r, c)) + float(p.residual[r*H+c]));
                        ss += float(raw[j]) * float(raw[j]);
                    }
                }
                float inv = rsqrtf(reduction_all<false>(ss, stats) / H + p.eps);
                #pragma unroll
                for (int j = 0; j < count; ++j) {
                    int c = threadIdx.x + j*threads;
                    if (c < H) {
                        float value = float(raw[j]) * inv;
                        if constexpr (Norm == 2) value = float(bf16(value));
                        if (p.norm) value *= float(p.norm[c]);
                        if (p.skip) p.skip[r*H+c] = raw[j];
                        p.out[r*H+c] = bf16(value);
                    }
                }
                __syncthreads();
            }
        }
    }
};

template<class P> __global__ void persistent(Args p) {
    auto grid = cooperative_groups::this_grid();
    P::router(p); grid.sync();
    P::select(p); grid.sync();
    P::template linear<true>(p); grid.sync();
    P::template linear<false>(p); grid.sync();
    P::combine(p);
}

template<class P, int S> __global__ void stage(Args p) {
    if constexpr (S == 0) P::router(p);
    if constexpr (S == 1) P::select(p);
    if constexpr (S == 2) P::template linear<true>(p);
    if constexpr (S == 3) P::template linear<false>(p);
    if constexpr (S == 4) P::combine(p);
    if constexpr (S == 5) P::down_combine(p);
}

template<class P, int S> inline hipError_t launch(Args p, hipStream_t stream) {
    void* args[] = {&p};
    int size = S == 1 && p.rows == 1 ? 64 : threads;
    return hipLaunchKernel(reinterpret_cast<const void*>(stage<P,S>),
        dim3(P::template blocks<S>(p.rows)), dim3(size), args, 0, stream);
}

template<class P> inline hipError_t activate(Args p, hipStream_t stream, bool packed = true) {
    if (auto err = launch<P,0>(p, stream)) return err;
    if (auto err = launch<P,1>(p, stream)) return err;
    if constexpr (P::hidden % 2048 == 0 && P::gate_blocks <= 65535) {
        if (packed && p.rows == 1) {
            gate_row<P::hidden,P::inter><<<P::gate_blocks,128,0,stream>>>(p);
            return hipGetLastError();
        }
    }
    return launch<P,2>(p, stream);
}

template<class P> inline hipError_t staged(Args p, hipStream_t stream, int mode) {
    // When replay substitutes stages for a cooperative launch, keep the
    // cooperative dot's reduction order, including on single-token inputs.
    if (auto err = activate<P>(p, stream, mode != 1)) return err;
    if constexpr (P::fuse_down) {
        if (mode != 2) return launch<P,5>(p, stream);
    }
    if (auto err = launch<P,3>(p, stream)) return err;
    return launch<P,4>(p, stream);
}
} // namespace mx4

template<int K, int N, int Experts, int Top, bool Repeat>
inline hipError_t mxfp4_linear(bf16* out, const bf16* x, const uint8_t* w,
        const uint8_t* scale, const int64_t* ids, int rows, hipStream_t stream) {
    static_assert(K > 0 && K % 32 == 0 && N > 0);
    static_assert(Top > 0 && Top <= Experts && Top <= 32 && Experts <= 1024);
    if (rows < 0) return hipErrorInvalidValue;
    if (!rows) return hipSuccess;
    int64_t n = int64_t(rows) * Top * N;
    int64_t blocks = 1 + (n - 1) / (mx4::threads / mx4::width<K,false>);
    void* args[] = {&out, &x, &w, &scale, &ids, &rows};
    return hipLaunchKernel(reinterpret_cast<const void*>(mx4::projection<K,N,Experts,Top,Repeat>),
        dim3(blocks < 65535 ? blocks : 65535), dim3(mx4::threads), args, 0, stream);
}

template<int H, int I, int Experts, int Top, int Norm>
inline hipError_t mxfp4_moe(bf16* out, const bf16* x, const bf16* router,
        const float* correction, const uint8_t* gu, const uint8_t* gs,
        const uint8_t* down, const uint8_t* ds, float* scores, int64_t* ids,
        float* probs, bf16* act, bf16* part, int rows, const bf16* residual,
        const bf16* norm, bf16* skip, float eps, int* choices, hipStream_t stream) {
    static_assert(H > 0 && H % 32 == 0 && I > 0 && I % 32 == 0);
    static_assert(Top > 0 && Top <= Experts && Top <= 32 && Experts <= 1024);
    using P = mx4::Plan<H,I,Experts,Top,Norm>;
    if (rows < 0) return hipErrorInvalidValue;
    if (!rows) return hipSuccess;
    mx4::Args p{out,x,router,correction,gu,gs,down,ds,scores,ids,probs,act,part,rows,residual,norm,skip,eps};
    hipStreamCaptureStatus status;
    hipError_t err = hipStreamIsCapturing(stream, &status);
    if (err != hipSuccess) return err;
    int* slot = row_choice(choices, rows);
    if (status != hipStreamCaptureStatusNone) {
        int mode = slot ? __atomic_load_n(slot, __ATOMIC_RELAXED) : 0;
        return mx4::staged<P>(p, stream, mode);
    }

    // Occupancy is specialization- and device-specific. Keep launch planning
    // out of the decode loop without sharing mutable state across threads.
    static thread_local int cached_device = -1, capacity = 0;
    int device;
    if ((err = hipGetDevice(&device)) != hipSuccess) return err;
    if (device != cached_device) {
        int cooperative, cus, resident;
        if ((err = hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device)) != hipSuccess) return err;
        if (cooperative) {
            if ((err = hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device)) != hipSuccess) return err;
            if ((err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident, mx4::persistent<P>, mx4::threads, 0)) != hipSuccess) return err;
            capacity = cus * (resident < 2 ? resident : 2);
        } else capacity = 0;
        cached_device = device;
    }
    auto launch = [&](int mode) {
        if (mode != 1) return mx4::staged<P>(p, stream, mode);
        int grid = P::template blocks<0>(rows);
        int other = P::template blocks<2>(rows);
        if (other > grid) grid = other;
        other = P::template blocks<3>(rows);
        if (other > grid) grid = other;
        if (grid > capacity) grid = capacity;
        void* args[] = {&p};
        return hipLaunchCooperativeKernel(mx4::persistent<P>, dim3(grid), dim3(mx4::threads), args, 0, stream);
    };
    if constexpr (P::fuse_down) {
        if (!capacity) return tune({3, 2}, slot, stream, launch);
        return tune({3, 2, 1}, slot, stream, launch);
    }
    if (!capacity) return launch(2);
    return tune({1, 2}, slot, stream, launch);
}
