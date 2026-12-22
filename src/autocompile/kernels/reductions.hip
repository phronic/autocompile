// One block per row. For multi-wave rows, replicate the four or eight
// partials in each wave and finish the reduction locally.
inline int reduction_threads(int width) { return width <= 256 ? 64 : 256; }

template<bool Max, class A>
__device__ __forceinline__ A reduction_pair(A a, A b) {
    if constexpr (!Max) return a + b;
    else if constexpr (std::is_same_v<A, float>) return fmaxf(a, b);
    else return a < b ? b : a;
}

template<bool Max, class A>
__device__ __forceinline__ A reduction_all(A v, A* partial) {
    #pragma unroll
    for (int d = 32; d; d >>= 1)
        v = reduction_pair<Max>(v, __shfl_xor(v, d, 64));
    if (blockDim.x != 64) {
        if ((threadIdx.x & 63) == 0) partial[threadIdx.x >> 6] = v;
        __syncthreads();
        v = partial[threadIdx.x & (blockDim.x / 64 - 1)];
        if (blockDim.x == 512) v = reduction_pair<Max>(v, __shfl_xor(v, 4, 64));
        v = reduction_pair<Max>(v, __shfl_xor(v, 2, 64));
        v = reduction_pair<Max>(v, __shfl_xor(v, 1, 64));
    }
    return v;
}

template<class T>
__device__ __forceinline__ void prefix_sum_row(int64_t* out, const T* x, int width, int row) {
    const int64_t start = int64_t(row) * width;
    const int lane = threadIdx.x & 63;
    unsigned long long carry = 0;
    for (int64_t chunk = 0; chunk < width; chunk += 64) {
        const int64_t j = chunk + lane;
        unsigned long long val = j < width ? x[start + j] : 0;
        #pragma unroll
        for (int d = 1; d < 64; d *= 2) {
            auto prev = __shfl_up(val, d, 64);
            if (lane >= d) val += prev;
        }
        if (j < width) out[start + j] = int64_t(val + carry);
        carry += __shfl(val, 63, 64);
    }
}

template<class T>
__global__ void prefix_sum_kernel(int64_t* out, const T* x, int width) {
    prefix_sum_row(out, x, width, blockIdx.x);
}

template<class T>
inline void prefix_sum(int64_t* out, const T* x, int rows, int width, hipStream_t stream) {
    prefix_sum_kernel<<<rows, 64, 0, stream>>>(out, x, width);
}

// Full 16-byte packets, four waves per row. Publish one sum per DPP row:
// four waves give exactly 16 partials, so a second DPP reduction replaces
// both cross-lane permutes and the broadcast of a single workgroup result.
namespace rms {
using Packet = uint32_t __attribute__((ext_vector_type(4), may_alias));

__device__ __forceinline__ void expand(Packet x, float* values) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[2*i] = __uint_as_float(x[i] << 16);
        values[2*i+1] = __uint_as_float(x[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ Packet pack(const float* values) {
    Packet result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) result[i] = bf16_pair(values[2*i], values[2*i+1]);
    return result;
}

template<int Width, bool Add>
__global__ __launch_bounds__(256) void rows(Packet* out, Packet* residual_out, const Packet* x,
                                            const Packet* residual, const Packet* weight, float eps) {
    constexpr int count = Width / (256 * 8);
    const int t = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * (Width / 8) + t;
    Packet input[count], skip[count], w[count];
    #pragma unroll
    for (int i = 0; i < count; ++i) input[i] = x[base + i*256];
    #pragma unroll
    for (int i = 0; i < count; ++i) if constexpr (Add) skip[i] = residual[base + i*256];
    #pragma unroll
    for (int i = 0; i < count; ++i) w[i] = weight[t + i*256];

    float values[count][8], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        expand(input[i], values[i]);
        if constexpr (Add) {
            float r[8];
            expand(skip[i], r);
            #pragma unroll
            for (int j = 0; j < 8; ++j) values[i][j] += r[j];
            residual_out[base + i*256] = pack(values[i]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(values[i][j], values[i][j], sum);
    }
    __shared__ float partial[16];
    sum = reduce16(sum);
    if (!(t & 15)) partial[t >> 4] = sum;
    __syncthreads();
    sum = reduce16(partial[t & 15]);
    // Every lane uses the same summation order, even on a DPP row rotate.
    sum = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sum)));
    const float inv = rsqrtf(sum * (1.f / Width) + eps);
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        float scale[8];
        expand(w[i], scale);
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[i][j] = values[i][j] * inv * scale[j];
        out[base + i*256] = pack(values[i]);
    }
}
} // namespace rms

// A PyTorch residual add rounds before normalization. Fused AITER RMSNorm
// normally uses the FP32 sum, rounding only the separately published residual.
template<class T, bool RMS, bool RoundNorm, bool FloatAdd = false, bool Gemma = false>
__device__ __forceinline__ void reduction_norm_row(T* out, T* residual_out, T* copy,
                                     const T* x, const T* residual, const T* weight,
                                     const T* bias, float eps, int width) {
    using A = std::conditional_t<RMS, float, double>;
    __shared__ A stats[2][8];
    const int64_t lane = threadIdx.x;
    using Raw = std::conditional_t<FloatAdd, float, T>;
    auto load = [&](int64_t c) -> Raw {
        if constexpr (FloatAdd) return float(x[c]) + float(residual[c]);
        else return residual ? T(float(x[c]) + float(residual[c])) : x[c];
    };
    const Raw first = lane < width ? load(lane) : Raw(0.f);
    auto moment = [](A a) { if constexpr (RMS) return a * a; else return a; };
    A sum = moment(A(float(first)));
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x)
        sum += moment(A(float(load(c))));
    A variance = reduction_all<false>(sum, stats[0]) / A(width), mean = 0;
    if constexpr (!RMS) {
        // Center before squaring: E[x*x] - E[x]^2 loses low variance rows.
        mean = variance;
        A d = A(float(first)) - mean;
        A squares = lane < width ? d * d : 0;
        for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x) {
            d = A(float(load(c))) - mean;
            squares += d * d;
        }
        variance = reduction_all<false>(squares, stats[1]) / A(width);
    }
    A inv;
    if constexpr (RMS) inv = rsqrtf(variance + eps);
    else inv = rsqrt(variance + eps);
    auto store = [&](int64_t c, Raw raw) {
        if (residual_out) residual_out[c] = T(raw);
        float y = float((A(float(raw)) - mean) * inv);
        if constexpr (RoundNorm) y = float(T(y));
        if constexpr (Gemma) y *= 1.f + float(weight[c]);
        else if (weight) y *= float(weight[c]);
        if (bias) y += float(bias[c]);
        out[c] = T(y);
        if (copy) copy[c] = T(y);
    };
    if (lane < width) store(lane, first);
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x) store(c, load(c));
}

// Keep one 16-byte packet per lane live across the reduction.
template<class T>
struct alignas(16) NormPacket { T val[8]; };

template<class T>
__device__ __forceinline__ NormPacket<T> norm_load(const T* p) {
    NormPacket<T> v;
    static_assert(sizeof(v) == 16);
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), 16);
    return v;
}

template<class T>
__device__ __forceinline__ void norm_store(T* p, const NormPacket<T>& v) {
    __builtin_memcpy(__builtin_assume_aligned(p, 16), &v, 16);
}

template<class... P>
__host__ __device__ __forceinline__ bool norm_aligned(P... ptrs) {
    return ((reinterpret_cast<uintptr_t>(ptrs) | ...) & 15) == 0;
}

template<class T, bool RoundNorm, bool FloatAdd = false, bool Gemma = false>
__device__ __forceinline__ void rms_packet_row(T* out, T* residual_out, T* copy,
        const T* x, const T* residual, const T* weight, const T* bias,
        float eps, int width) {
    const int c = int(threadIdx.x) * 8;
    NormPacket<T> raw, w, b;
    float full[8], sum = 0.f;
    if (c < width) {
        raw = norm_load(x + c);
        if (weight) w = norm_load(weight + c);
        if (bias) b = norm_load(bias + c);
        if (FloatAdd || residual) {
            auto r = norm_load(residual + c);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                full[i] = float(raw.val[i]) + float(r.val[i]);
                raw.val[i] = T(full[i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = FloatAdd ? full[i] : float(raw.val[i]);
            sum += v * v;
        }
    }
    __shared__ float stats[8];
    float inv = rsqrtf(reduction_all<false>(sum, stats) / float(width) + eps);
    if (c >= width) return;
    if (residual_out) norm_store(residual_out + c, raw);
    NormPacket<T> y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = (FloatAdd ? full[i] : float(raw.val[i])) * inv;
        if constexpr (RoundNorm) v = float(T(v));
        if constexpr (Gemma) v *= 1.f + float(w.val[i]);
        else if (weight) v *= float(w.val[i]);
        if (bias) v += float(b.val[i]);
        y.val[i] = T(v);
    }
    norm_store(out + c, y);
    if (copy) norm_store(copy + c, y);
}

template<class T, bool RMS, bool RoundNorm, bool FloatAdd, bool Gemma, bool Packed = false>
__global__ void reduction_norm_kernel(T* out, T* residual_out, const T* x,
        const T* residual, const T* weight, const T* bias, float eps, int width) {
    int64_t base = int64_t(blockIdx.x) * width;
    if (residual_out) residual_out += base;
    if (residual) residual += base;
    if constexpr (Packed)
        rms_packet_row<T, RoundNorm, FloatAdd, Gemma>(out + base, residual_out, nullptr,
                x + base, residual, weight, bias, eps, width);
    else
        reduction_norm_row<T, RMS, RoundNorm, FloatAdd, Gemma>(out + base, residual_out, nullptr,
                x + base, residual, weight, bias, eps, width);
}

__host__ __device__ inline bool norm_packet_width(int width) {
    return width >= 512 && width <= 2 * 256 * 8 && !(width & 7);
}

template<class T, bool RMS, bool RoundNorm, bool FloatAdd = false, bool Gemma = false>
inline void normalize(T* out, T* residual_out, const T* x, const T* residual,
                      const T* weight, const T* bias, float eps, int rows,
                      int width, hipStream_t stream) {
    if constexpr (RMS && sizeof(T) == 2) {
        if (norm_packet_width(width) && norm_aligned(out, residual_out, x, residual, weight, bias)) {
            int threads = width <= 256 * 8 ? 256 : 512;
            reduction_norm_kernel<T, true, RoundNorm, FloatAdd, Gemma, true><<<rows, threads, 0, stream>>>(
                out, residual_out, x, residual, weight, bias, eps, width);
            return;
        }
    }
    reduction_norm_kernel<T, RMS, RoundNorm, FloatAdd, Gemma><<<rows, reduction_threads(width), 0, stream>>>(
        out, residual_out, x, residual, weight, bias, eps, width);
}

template<int Width, bool Add>
inline void packet_rms(bf16* out, bf16* residual_out, const bf16* x, const bf16* residual,
                       const bf16* weight, float eps, int rows, hipStream_t stream) {
    static_assert(Width % 2048 == 0);
    if (norm_aligned(out, residual_out, x, residual, weight)) {
        using P = rms::Packet;
        rms::rows<Width, Add><<<rows, 256, 0, stream>>>(
            reinterpret_cast<P*>(out), reinterpret_cast<P*>(residual_out),
            reinterpret_cast<const P*>(x), reinterpret_cast<const P*>(residual),
            reinterpret_cast<const P*>(weight), eps);
        return;
    }
    normalize<bf16, true, false, Add>(out, residual_out, x, residual, weight, nullptr,
                                      eps, rows, Width, stream);
}

// One wave owns a complete head. Use its registers for the two halves
// of a rotation, including PyTorch's intermediate half-precision rounding.
template<class T, int D, int R, bool RoundNorm>
__device__ __forceinline__ void norm_rope_head(T* out, const T* x, const T* weight,
        const T* cos, const T* sin, Stride4 cs, Stride4 ss, float eps) {
    const int lane = threadIdx.x;
    float v[D / 64], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < D / 64; ++i) {
        v[i] = float(x[i * 64 + lane]);
        sum += v[i] * v[i];
    }
    #pragma unroll
    for (int bit = 32; bit; bit /= 2) sum += __shfl_xor(sum, bit);
    float inv = rsqrtf(sum / D + eps);
    #pragma unroll
    for (int i = 0; i < D / 64; ++i) {
        v[i] *= inv;
        if constexpr (RoundNorm) v[i] = float(T(v[i]));
        if (weight) v[i] *= float(weight[i * 64 + lane]);
        v[i] = float(T(v[i]));
    }
    #pragma unroll
    for (int i = 0; i < D / 64; ++i) {
        int j = i * 64 + lane;
        float y = v[i];
        if (j < R) {
            float other;
            if constexpr (R <= 64) other = __shfl_xor(v[i], R / 2);
            else other = v[i ^ (R / 128)];
            if (j < R / 2) other = -other;
            y = float(T(y * float(cos[j * cs.d]))) + float(T(other * float(sin[j * ss.d])));
        }
        out[j] = T(y);
    }
}

template<class T, int D, int R, bool RoundNorm>
__global__ void norm_rope_kernel(T* out, const T* x, const T* weight, const T* cos, const T* sin,
                                 Stride4 cs, Stride4 ss, float eps, int seq, int heads) {
    const int64_t row = blockIdx.x;
    const int h = row % heads, t = row / heads % seq, b = row / heads / seq;
    cos += b * cs.b + t * cs.h + h * cs.t;
    sin += b * ss.b + t * ss.h + h * ss.t;
    norm_rope_head<T,D,R,RoundNorm>(out + row*D, x + row*D, weight, cos, sin, cs, ss, eps);
}

template<class T, int D, int R, bool RoundNorm>
__global__ void norm_cache_kernel(T* out, T* keys, T* values, const T* q, const T* qw, const T* k,
        const T* kw, const T* v, const int64_t* pos, const T* cos, const T* sin, Stride4 cs,
        Stride4 ss, float eps, int heads, int kv, int capacity) {
    const int h = blockIdx.x % (heads + kv);
    const int64_t b = blockIdx.x / (heads + kv);
    cos += b * cs.b;
    sin += b * ss.b;
    if (h < heads) {
        const int64_t j = (b * heads + h) * D;
        norm_rope_head<T,D,R,RoundNorm>(out + j, q + j, qw, cos, sin, cs, ss, eps);
    } else {
        const int64_t row = b * kv + h - heads;
        const int64_t dst = (row * capacity + checked_index(*pos, capacity, false)) * D;
        norm_rope_head<T,D,R,RoundNorm>(keys + dst, k + row*D, kw, cos, sin, cs, ss, eps);
        #pragma unroll
        for (int i = threadIdx.x; i < D; i += 64) values[dst+i] = v[row*D+i];
    }
}

template<class T, int D, int R, bool RoundNorm>
inline void norm_cache(T* out, T* keys, T* values, const T* q, const T* qw, const T* k,
        const T* kw, const T* v, const int64_t* pos, const T* cos, const T* sin, Stride4 cs,
        Stride4 ss, float eps, int batch, int heads, int kv, int capacity, hipStream_t stream) {
    norm_cache_kernel<T,D,R,RoundNorm><<<batch*(heads+kv),64,0,stream>>>(
        out, keys, values, q, qw, k, kw, v, pos, cos, sin, cs, ss, eps, heads, kv, capacity);
}

template<class T, int D, int R, bool RoundNorm>
inline void norm_rope(T* out, const T* x, const T* weight, const T* cos, const T* sin,
                      Stride4 cs, Stride4 ss, float eps, int seq, int heads, int rows, hipStream_t stream) {
    norm_rope_kernel<T,D,R,RoundNorm><<<rows, 64, 0, stream>>>(
        out, x, weight, cos, sin, cs, ss, eps, seq, heads);
}

template<class T, int N>
struct NormCatGroup {
    struct Branch {
        const T* x;
        const T* weight;
        T* copy;
        int width, offset;
        float eps;
        bool round_norm;
    } branches[N];
};

template<class T, bool RoundNorm>
__device__ __forceinline__ void norm_cat_row(T* out, T* copy, const T* x,
        const T* weight, int width, float eps) {
    if constexpr (sizeof(T) == 2) {
        if (norm_packet_width(width) && norm_aligned(out, copy, x, weight)) {
            rms_packet_row<T, RoundNorm>(out, nullptr, copy, x, nullptr, weight, nullptr, eps, width);
            return;
        }
    }
    reduction_norm_row<T, true, RoundNorm>(out, nullptr, copy, x, nullptr, weight, nullptr, eps, width);
}

template<class T, int N>
__global__ void reduction_norm_cat_kernel(T* out, const NormCatGroup<T, N> group, int stride) {
    const auto& b = group.branches[blockIdx.y];
    int64_t base = int64_t(blockIdx.x) * b.width;
    T* dst = out + int64_t(blockIdx.x) * stride + b.offset;
    T* copy = b.copy ? b.copy + base : nullptr;
    if (b.round_norm)
        norm_cat_row<T, true>(dst, copy, b.x + base, b.weight, b.width, b.eps);
    else
        norm_cat_row<T, false>(dst, copy, b.x + base, b.weight, b.width, b.eps);
}

template<class T, int N>
inline void normalize_cat(T* out, NormCatGroup<T, N> group, int rows, int stride, hipStream_t stream) {
    int width = 0;
    for (const auto& b : group.branches) if (b.width > width) width = b.width;
    int threads = width > 256 * 8 ? 512 : reduction_threads(width);
    reduction_norm_cat_kernel<<<dim3(rows, N), threads, 0, stream>>>(out, group, stride);
}

template<class T>
__global__ void reduction_softmax_kernel(T* out, const T* x, int width) {
    __shared__ float stats[2][4];
    const int64_t base = int64_t(blockIdx.x) * width, lane = threadIdx.x;
    const float first = lane < width ? float(x[base + lane]) : -INFINITY;
    float m = first;
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x)
        m = fmaxf(m, float(x[base + c]));
    m = reduction_all<true>(m, stats[0]);
    // A NaN ignored by fmaxf still propagates through the sum of exponentials.
    const float e = lane < width ? expf(first - m) : 0.f;
    float sum = e;
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x)
        sum += expf(float(x[base + c]) - m);
    const float inv = 1.f / reduction_all<false>(sum, stats[1]);
    if (lane < width) out[base + lane] = T(e * inv);
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x)
        out[base + c] = T(expf(float(x[base + c]) - m) * inv);
}

template<class T>
inline void softmax(T* out, const T* x, int rows, int width, hipStream_t stream) {
    reduction_softmax_kernel<<<rows, reduction_threads(width), 0, stream>>>(out, x, width);
}

// Unsigned integer order: NaNs above +inf, signed zeros equal, lower index
// wins ties. Zero is below every valid key, including the key for -inf.
using reduction_key_t = unsigned long long;
__device__ __forceinline__ reduction_key_t reduction_key(float value, unsigned col) {
    unsigned bits = __float_as_uint(value), absbits = bits & 0x7fffffffu;
    if (!absbits) bits = 0;
    unsigned ordered = absbits > 0x7f800000u ? ~0u :
                       (bits >> 31 ? ~bits : bits ^ 0x80000000u);
    return (reduction_key_t(ordered) << 32) | ~col;
}

// Keep global column indices in the low bits. Comparing tile winners is
// then exactly the same operation as comparing any two input elements.
template<class T, bool Final>
__global__ void top1_tiles(T* values, int64_t* indices, int64_t* scratch, const T* x,
                           int rows, int width, int tiles) {
    int64_t row = blockIdx.y + int64_t(blockIdx.z) * gridDim.y;
    if (row >= rows) return;
    x += row * width;
    scratch += row * tiles;
    const int lane = threadIdx.x;
    reduction_key_t best = 0;
    if constexpr (Final) {
        if (lane < tiles) best = reduction_key_t(scratch[lane]);
    } else {
        #pragma unroll 4
        for (int64_t col = int64_t(blockIdx.x) * 256 + lane; col < width; col += 256 * tiles)
            best = reduction_pair<true>(best, reduction_key(float(x[col]), col));
    }
    __shared__ reduction_key_t partial[4];
    auto winner = reduction_all<true>(best, partial);
    if (!lane) {
        if constexpr (Final) {
            unsigned col = ~unsigned(winner);
            indices[row] = col;
            values[row] = x[col];
        } else scratch[blockIdx.x] = int64_t(winner);
    }
}

template<class T>
inline hipError_t split_top1(T* values, int64_t* indices, int64_t* scratch, const T* x,
                             int rows, int width, int tiles, hipStream_t stream) {
    int ny = rows < 65535 ? rows : 65535, nz = 1 + (rows - 1) / ny;
    top1_tiles<T,false><<<dim3(tiles,ny,nz),256,0,stream>>>(values,indices,scratch,x,rows,width,tiles);
    if (auto err = hipGetLastError()) return err;
    top1_tiles<T,true><<<dim3(1,ny,nz),256,0,stream>>>(values,indices,scratch,x,rows,width,tiles);
    return hipGetLastError();
}

template<class T, int K>
__global__ void reduction_topk_kernel(T* values, int64_t* indices, const T* x, int width) {
    static_assert(0 < K && K <= 32);
    __shared__ reduction_key_t partial[2][4];
    const int64_t base = int64_t(blockIdx.x) * width, lane = threadIdx.x;
    const reduction_key_t first = lane < width ? reduction_key(float(x[base + lane]), lane) : 0;
    reduction_key_t best = first;
    for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x)
        best = reduction_pair<true>(best, reduction_key(float(x[base + c]), c));
    for (int rank = 0; rank < K; ++rank) {
        // Alternate LDS slots so a fast wave cannot overwrite unread partials.
        const reduction_key_t winner = reduction_all<true>(best, partial[rank & 1]);
        if (lane == 0) {
            const unsigned col = ~unsigned(winner);
            const int64_t dst = int64_t(blockIdx.x) * K + rank;
            indices[dst] = col;
            values[dst] = x[base + col];
        }
        if (rank + 1 < K && best == winner) {
            best = first < winner ? first : 0;
            for (int64_t c = lane + blockDim.x; c < width; c += blockDim.x) {
                const auto key = reduction_key(float(x[base + c]), c);
                if (key < winner) best = reduction_pair<true>(best, key);
            }
        }
    }
}

template<class T, int K>
inline void topk(T* values, int64_t* indices, const T* x, int rows, int width, hipStream_t stream) {
    reduction_topk_kernel<T, K><<<rows, reduction_threads(width), 0, stream>>>(values, indices, x, width);
}
