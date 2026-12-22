// Spread the Q and K heads of even a single token across the GPU. Each
// lane owns both partners, including for pitched slices of a packed QKV.
template<class T, class C, class I, bool Neox, bool Suffix, bool RoundMul>
__global__ void rotary_qk_kernel(T* qo, T* ko, const T* q, const T* k, const I* positions,
        const C* cos, const C* sin, const I* offsets, int d, int half, int capacity,
        int64_t pitch, int nq, int nk, int64_t qs, int64_t ks, int64_t os, int64_t ts) {
    const int64_t row = blockIdx.x;
    int64_t pos = positions[row];
    if (offsets) pos += offsets[row];
    int64_t idx = checked_index(pos, capacity, false) * pitch;
    for (int64_t col = int64_t(blockIdx.y) * d; col < int64_t(nq) + nk; col += int64_t(gridDim.y) * d) {
        const T* src = col < nq ? q + row * qs + col : k + row * ks + (col - nq);
        T* dst = col < nq ? qo + row * os + col : ko + row * ts + (col - nq);
        for (int c = threadIdx.x; c < half; c += blockDim.x) {
            const int lo = (Suffix ? d - 2 * half : 0) + (Neox ? c : 2 * c);
            const int hi = lo + (Neox ? half : 1);
            float x = float(src[lo]), y = float(src[hi]);
            float a = float(cos[idx + c]), b = float(sin[idx + c]);
            auto mul = [](float x, float y) {
                if constexpr (RoundMul) return float(T(x * y));
                else return x * y;
            };
            dst[lo] = T(mul(x, a) - mul(y, b));
            dst[hi] = T(mul(y, a) + mul(x, b));
        }
        if (src != dst) {
            int start = Suffix ? 0 : 2 * half;
            for (int64_t c = threadIdx.x; c < d - 2 * half; c += blockDim.x)
                dst[start + c] = src[start + c];
        }
    }
}

template<class T, class C, class I, bool Neox, bool Suffix, bool RoundMul>
inline void rotary_qk(T* qo, T* ko, const T* q, const T* k, const I* pos, const C* cos, const C* sin,
        const I* offsets, int rows, int d, int half, int capacity, int64_t pitch, int nq, int nk,
        int64_t qs, int64_t ks, int64_t os, int64_t ts, hipStream_t stream) {
    const int heads = nq / d + nk / d;
    dim3 grid(rows, heads < 65535 ? heads : 65535);
    int threads = half <= 64 ? 64 : half <= 128 ? 128 : 256;
    rotary_qk_kernel<T, C, I, Neox, Suffix, RoundMul><<<grid, threads, 0, stream>>>(
        qo, ko, q, k, pos, cos, sin, offsets, d, half, capacity, pitch, nq, nk, qs, ks, os, ts);
}

// Adjacent lanes own eight paired channels of a head. Reuse the input
// halves for both rotated outputs and never materialize the rotated keys.
template<class T, int D, int H, int KV>
__global__ void rope_cache_kernel(T* out, T* keys, T* values, const T* q, const T* k, const T* v,
        const int64_t* pos, const T* cos, const T* sin, Stride4 os, Stride4 qs, Stride4 ks,
        Stride4 vs, Stride4 cs, Stride4 ss, int seq, int capacity, int rows) {
    constexpr int lanes = D / 16, half = D / 2;
    const int row = blockIdx.x * (64 / lanes) + threadIdx.x / lanes;
    if (row >= rows) return;
    const int offset = (threadIdx.x % lanes) * 8;
    const int head = row % (H + KV), t = row / (H + KV) % seq, b = row / (H + KV) / seq;
    const int h = head < H ? head : head - H;
    auto at = [&](Stride4 s) { return b*s.b + h*s.h + t*s.t + offset; };
    const T* src = head < H ? q + at(qs) : k + at(ks);
    cos += at(cs);
    sin += at(ss);
    using Packet = LanePacket<T, 8>;
    Packet left = load_packet<Packet>(src), right = load_packet<Packet>(src + half);
    Packet cl = load_packet<Packet>(cos), cr = load_packet<Packet>(cos + half);
    Packet sl = load_packet<Packet>(sin), sr = load_packet<Packet>(sin + half);
    T* dst;
    if (head < H) {
        dst = out + at(os);
    } else {
        const auto index = ((int64_t(b)*KV + h)*capacity + checked_index(pos[t], capacity, false))*D + offset;
        dst = keys + index;
        v += at(vs);
        store_packet(values + index, load_packet<Packet>(v));
        store_packet(values + index + half, load_packet<Packet>(v + half));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = float(left.x[i]), y = float(right.x[i]);
        left.x[i] = T(float(T(x * float(cl.x[i]))) + float(T(-y * float(sl.x[i]))));
        right.x[i] = T(float(T(y * float(cr.x[i]))) + float(T(x * float(sr.x[i]))));
    }
    store_packet(dst, left);
    store_packet(dst + half, right);
}

template<class T, int D, int H, int KV>
inline void rope_cache(T* out, T* keys, T* values, const T* q, const T* k, const T* v,
        const int64_t* pos, const T* cos, const T* sin, Stride4 os, Stride4 qs, Stride4 ks,
        Stride4 vs, Stride4 cs, Stride4 ss, int batch, int seq, int capacity, hipStream_t stream) {
    constexpr int heads_per_wave = 1024 / D;
    int rows = batch * seq * (H + KV);
    rope_cache_kernel<T,D,H,KV><<<1 + (rows - 1) / heads_per_wave, 64, 0, stream>>>(
        out, keys, values, q, k, v, pos, cos, sin, os, qs, ks, vs, cs, ss, seq, capacity, rows);
}
