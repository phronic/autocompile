// A wave owns 16 queries. Compute K @ Q.T so each column of the score
// fragment stays with one query. Its four probabilities per lane feed
// V.T @ P directly; no scores, masks or transposes go to global memory.
template<class T, int D, int V, int Window, bool Manual>
__global__ void prefill_kernel(T* out, const T* q, const T* k, const T* v,
        const int64_t* positions, const float* sink, Stride4 os, Stride4 qs, Stride4 ks, Stride4 vs, Stride4 ss,
        int group, int queries, int keys, float scale) {
#if defined(__gfx942__)
    constexpr int channels = V / 16;
    using Value = short __attribute__((ext_vector_type(channels)));
    const int lane = threadIdx.x % 16, part = threadIdx.x / 16;
    const int row = blockIdx.x * 16 + lane, h = blockIdx.y, kh = h / group, b = blockIdx.z;
    int count = keys;
    const int64_t end = row >= queries ? -1 : prefix_end(positions ? positions + row : nullptr, row, queries, keys);
    const int start = key_range<Window>(end, count);
    const int stop = start + count;
    int lo = count ? start : keys, hi = stop;
    #pragma unroll
    for (int d = 8; d; d /= 2) {
        lo = min(lo, __shfl_xor(lo, d, 16));
        hi = max(hi, __shfl_xor(hi, d, 16));
    }
    k += b * ks.b + kh * ks.h;
    v += b * vs.b + kh * vs.h;
    ProjectionBits query[D / 16]{};
    if (row < queries) {
        q += b * qs.b + h * qs.h + row * qs.t;
        #pragma unroll
        for (int i = 0; i < D / 16; ++i)
            query[i] = load_packet<ProjectionBits>(q + i * 16 + part * 4);
    }
    float high = -INFINITY, mass = 0.f;
    if constexpr (Manual) {
        if (sink && row < queries) {
            high = sink[b * ss.b + h * ss.h + row * ss.t];
            mass = high == -INFINITY ? 0.f : isfinite(high) ? 1.f : NAN;
        }
    }
    ProjectionAcc acc[channels]{};
    for (int64_t base = lo; base < hi; base += 16) {
        ProjectionBits key[D / 16]{};
        if (base + lane < hi) {
            const T* src = k + (base + lane) * ks.t;
            #pragma unroll
            for (int i = 0; i < D / 16; ++i)
                key[i] = load_packet<ProjectionBits>(src + i * 16 + part * 4);
        }
        Value values[4]{};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int64_t s = base + part * 4 + i;
            if (s < hi) values[i] = load_packet<Value>(v + s * vs.t + lane * channels);
        }
        ProjectionAcc score{};
        #pragma unroll
        for (int i = 0; i < D / 16; ++i)
            score = projection_mfma<T>(key[i], query[i], score);
        float peak = high;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int64_t s = base + part * 4 + i;
            score[i] = s >= start && s < stop ? score[i] * scale : -INFINITY;
            peak = fmaxf(peak, score[i]);
        }
        peak = fmaxf(peak, __shfl_xor(peak, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 32));
        const float keep = high == peak ? 1.f : attention_exp(high - peak);
        high = peak;
        std::conditional_t<Manual, ProjectionAcc, ProjectionBits> prob;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = score[i] == -INFINITY ? 0.f : attention_exp(score[i] - peak);
            sum += p;
            if constexpr (Manual) prob[i] = p;
            else prob[i] = __builtin_bit_cast(short, T(p));
        }
        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);
        mass = fmaf(keep, mass, sum);
        #pragma unroll
        for (int c = 0; c < channels; ++c) {
            if constexpr (Manual) {
                // The explicit float softmax @ V path must not round P to
                // the input dtype. Four FP32 MFMAs cover the same 16 keys.
                acc[c] *= keep;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    // Materialize the lane: bit_cast on a Clang vector
                    // subscript can read the base element for every index.
                    const short bits = values[i][c];
                    const float value = float(__builtin_bit_cast(T, bits));
                    acc[c] = __builtin_amdgcn_mfma_f32_16x16x4f32(value, prob[i], acc[c], 0, 0, 0);
                }
            } else {
                ProjectionBits column{values[0][c], values[1][c], values[2][c], values[3][c]};
                acc[c] = projection_mfma<T>(column, prob, acc[c] * keep);
            }
        }
    }
    if (row >= queries) return;
    out += b * os.b + h * os.h + row * os.t;
    const float inv = mass == 0.f ? (Manual ? NAN : 0.f) : 1.f / mass;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        LanePacket<T, channels> result;
        #pragma unroll
        for (int c = 0; c < channels; ++c) result.x[c] = T(acc[c][i] * inv);
        T* dst = out + (part * 4 + i) * channels * os.d;
        if (os.d == 1) store_packet(dst, result);
        else {
            #pragma unroll
            for (int c = 0; c < channels; ++c) dst[c * os.d] = result.x[c];
        }
    }
#endif
}

// Full causal tiles have no per-row cursor or edge predicates before
// the diagonal. Pipeline consecutive K/V tiles in registers and keep
// each lane's own softmax denominator until the final output reduction.
namespace prefill {
#if defined(__gfx942__)
using Pack = short __attribute__((ext_vector_type(8), may_alias));

struct Row {
    Pack x[4];

    __device__ __forceinline__ void load(const Pack* p, int part) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = p[part + i*4];
    }

    // Permute Q and K identically along D to use 128-bit loads, then
    // extract the two MFMA operands without a cross-lane transpose.
    __device__ __forceinline__ ProjectionBits fragment(int i) const {
        Pack v = x[i/2];
        return i & 1 ? __builtin_shufflevector(v, v, 4,5,6,7)
                     : __builtin_shufflevector(v, v, 0,1,2,3);
    }
};

struct Tile {
    Row key;
    Pack values[4];

    __device__ __forceinline__ void load(const Pack* k, const Pack* v, int64_t kt, int64_t vt,
                                         int lane, int part) {
        key.load(k + lane * kt, part);
        #pragma unroll
        for (int i = 0; i < 4; ++i) values[i] = v[(part*4 + i) * vt + lane];
    }
};

template<class T>
__device__ __forceinline__ ProjectionBits narrow(ProjectionAcc x) {
    if constexpr (std::is_same_v<T, f16>) {
        return __builtin_bit_cast(ProjectionBits, __builtin_convertvector(x, ProjectionHalf));
    } else {
        using Pair = unsigned __attribute__((ext_vector_type(2)));
        Pair p{bf16_pair(x[0], x[1]), bf16_pair(x[2], x[3])};
        return __builtin_bit_cast(ProjectionBits, p);
    }
}

template<class T>
struct State {
    Row query;
    ProjectionAcc acc[8]{};
    float high = -INFINITY, mass = 0.f;

    template<bool Diagonal>
    __device__ __forceinline__ void update(const Tile& tile, float scale, int lane, int part) {
        ProjectionAcc score{};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            score = projection_mfma<T>(tile.key.fragment(i), query.fragment(i), score);
        score *= scale;
        float peak = high;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (Diagonal) if (part*4 + i > lane) score[i] = -INFINITY;
            peak = fmaxf(peak, score[i]);
        }
        peak = fmaxf(peak, __shfl_xor(peak, 16));
        peak = fmaxf(peak, __shfl_xor(peak, 32));
        // Even the first diagonal tile contains a live key in each row.
        float keep = __builtin_amdgcn_exp2f(high - peak);
        high = peak;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            score[i] = __builtin_amdgcn_exp2f(score[i] - peak);
            sum += score[i];
        }
        mass = fmaf(keep, mass, sum);
        ProjectionBits prob = narrow<T>(score);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ProjectionBits column{tile.values[0][i], tile.values[1][i], tile.values[2][i], tile.values[3][i]};
            acc[i] = projection_mfma<T>(column, prob, acc[i] * keep);
        }
    }

    __device__ __forceinline__ void store(Pack* out, int part) {
        mass += __shfl_xor(mass, 16);
        mass += __shfl_xor(mass, 32);
        const float inv = __builtin_amdgcn_rcpf(mass);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ProjectionAcc lo, hi;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                lo[c] = acc[c][i] * inv;
                hi[c] = acc[c+4][i] * inv;
            }
            out[part*4+i] = __builtin_shufflevector(narrow<T>(lo), narrow<T>(hi), 0,1,2,3,4,5,6,7);
        }
    }
};
#endif

template<class T>
__global__ __launch_bounds__(64) void causal(T* out, const T* q, const T* k, const T* v,
        int queries, int keys, int group, Stride4 os, Stride4 qs, Stride4 ks, Stride4 vs, float scale) {
#if defined(__gfx942__)
    // Put consecutive GQA heads next to each other. Start the longest
    // prefixes first so the last wave of blocks does less work.
    const int h = blockIdx.x, kh = h / group, b = blockIdx.z;
    const int row = queries - (blockIdx.y + 1) * 16, lane = threadIdx.x % 16, part = threadIdx.x / 16;
    const int diagonal = keys - queries + row;
    const auto* kp = reinterpret_cast<const Pack*>(k + b*ks.b + kh*ks.h);
    const auto* vp = reinterpret_cast<const Pack*>(v + b*vs.b + kh*vs.h);
    State<T> state;
    state.query.load(reinterpret_cast<const Pack*>(q + b*qs.b + h*qs.h + (row+lane)*qs.t), part);
    Tile tile;
    tile.load(kp, vp, ks.t/8, vs.t/8, lane, part);
    #pragma unroll 1
    for (int i = 16; i <= diagonal; i += 16) {
        Tile next;
        next.load(kp + i*(ks.t/8), vp + i*(vs.t/8), ks.t/8, vs.t/8, lane, part);
        // Issue next tile's loads before the first dependency on this tile.
        __builtin_amdgcn_sched_barrier(0);
        state.template update<false>(tile, scale, lane, part);
        tile = next;
    }
    state.template update<true>(tile, scale, lane, part);
    state.store(reinterpret_cast<Pack*>(out + b*os.b + h*os.h + (row+lane)*os.t), part);
#endif
}
} // namespace prefill

template<class T, int D, int V, int Window, bool Manual>
inline void prefill_attention(T* out, const T* q, const T* k, const T* v,
        const int64_t* positions, const float* sink, Stride4 os, Stride4 qs, Stride4 ks, Stride4 vs, Stride4 ss,
        int batch, int heads, int kv_heads, int queries, int keys, float scale, hipStream_t stream) {
    if constexpr (!Manual && Window == 0 && D == 128 && V == 128 && sizeof(T) == 2) {
        auto packed = [](const T* p, Stride4 s) {
            return !(uintptr_t(p) & 15) && !((s.b | s.h | s.t) & 7) && s.d == 1;
        };
        if (!positions && !sink && keys >= queries && !((keys | queries) & 15) && queries/16 <= 65535
                && packed(q, qs) && packed(k, ks) && packed(v, vs) && packed(out, os)) {
            dim3 grid(heads, queries/16, batch);
            prefill::causal<T><<<grid, 64, 0, stream>>>(out, q, k, v, queries, keys, heads / kv_heads,
                    os, qs, ks, vs, scale * 1.4426950408889634f);
            return;
        }
    }
    dim3 grid(1 + (queries - 1) / 16, heads, batch);
    prefill_kernel<T,D,V,Window,Manual><<<grid, 64, 0, stream>>>(out, q, k, v, positions, sink,
        os, qs, ks, vs, ss, heads / kv_heads, queries, keys, scale);
}
