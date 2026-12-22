template<class Slot>
__device__ __forceinline__ int64_t key_position(const Slot* slots, int capacity, int b,
                                                int keys, int64_t s) {
    if constexpr (std::is_void_v<Slot>) return s;
    else return checked_index(slots[int64_t(b) * keys + s], capacity, true);
}

// Inclusive query cursor. Clamp both ends before doing any pointer math;
// the cursor need not lie inside the cache for a standalone mask.
template<int Window>
__device__ __forceinline__ int key_range(int64_t pos, int& keys) {
    int stop = pos < 0 ? 0 : pos >= keys ? keys : int(pos) + 1;
    int64_t start = Window > 0 && pos >= Window ? pos - (Window - 1) : 0;
    if (start >= stop) {
        keys = 0;
        return 0;
    }
    keys = stop - int(start);
    return int(start);
}

// Dense flash attention aligns the end of Q with the end of K. A null
// cursor denotes this implicit sequence, even for rectangular chunks.
template<class Mask>
__device__ __forceinline__ int64_t prefix_end(const Mask* cursor, int64_t row, int queries, int keys) {
    return cursor ? int64_t(*cursor) : row + (keys - queries);
}

// A lane group owns a strided subsequence of keys. Its lanes split both
// feature vectors; adjacent query rows reuse the same K and V registers.
// Decode uses additional waves on the same row instead of allocating split-K
// storage in global memory. Only their final softmax states cross wave boundaries.
template<class T, class Mask, int D, int V, bool Manual, int Rows, int Waves, int Window, class Slot>
__global__ void attention_rows_kernel(T* out, const T* q, const T* k, const T* v,
                                      const Mask* mask, const float* sink, const Slot* slots,
                                      int capacity, Stride4 os, Stride4 qs,
                                      Stride4 ks, Stride4 vs, Stride4 ms, Stride4 ss, int heads,
                                      int kv_heads, int queries, int keys, float scale,
                                      bool causal) {
    constexpr int width = D <= 4 && V <= 4 ? 4 : D <= 8 && V <= 8 ? 8 : 16;
    constexpr int nq = (D + width - 1) / width, nv = (V + width - 1) / width;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64, x = lane % width;
    const int h = blockIdx.y, b = blockIdx.z, kh = h / (heads / kv_heads);
    const int64_t first = int64_t(blockIdx.x) * Rows;
    q += b * qs.b + h * qs.h + first * qs.t;
    k += b * ks.b + kh * ks.h;
    v += b * vs.b + kh * vs.h;
    out += b * os.b + h * os.h + first * os.t;
    if (mask) mask += b * ms.b + h * ms.h + first * ms.t;
    if constexpr (Window >= 0) {
        static_assert(Rows == 1 && std::is_void_v<Slot>);
        int start = key_range<Window>(prefix_end(mask, first, queries, keys), keys);
        k += start * ks.t;
        v += start * vs.t;
        mask = nullptr;
    }

    float query[Rows][nq], acc[Rows][nv] = {}, high[Rows], mass[Rows] = {};
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        high[r] = -INFINITY;
        if constexpr (Manual) {
            // Give the zero-valued sink to exactly one key group, not every wave.
            if (sink && threadIdx.x < width && first + r < queries) {
                high[r] = float(sink[b * ss.b + h * ss.h + (first + r) * ss.t]);
                mass[r] = high[r] == -INFINITY ? 0.f : isfinite(high[r]) ? 1.f : NAN;
            }
        }
        #pragma unroll
        for (int i = 0; i < nq; ++i) {
            int d = i * width + x;
            query[r][i] = first + r < queries && d < D ? float(q[r * qs.t + d * qs.d]) : 0.f;
        }
    }
    const int64_t stop = causal && first + Rows < keys ? first + Rows : keys;
    for (int64_t s = threadIdx.x / width; s < stop; s += Waves * 64 / width) {
        const int64_t pos = key_position(slots, capacity, b, keys, s);
        float dot[Rows] = {};
        #pragma unroll
        for (int i = 0; i < nq; ++i) {
            int d = i * width + x;
            float key = d < D ? float(k[pos * ks.t + d * ks.d]) : 0.f;
            #pragma unroll
            for (int r = 0; r < Rows; ++r) dot[r] = fmaf(query[r][i], key, dot[r]);
        }
        float val[nv];
        #pragma unroll
        for (int j = 0; j < nv; ++j) {
            int d = j * width + x;
            val[j] = d < V ? float(v[pos * vs.t + d * vs.d]) : 0.f;
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (first + r >= queries || (causal && s > first + r)) continue;
            float bias = 0.f;
            if (mask) {
                const Mask m = mask[r * ms.t + s * ms.d];
                if constexpr (std::is_same_v<Mask, bool>) { if (!m) continue; }
                else { bias = float(m); if (bias == -INFINITY) continue; }
            }
            float score = dot[r];
            #pragma unroll
            for (int n = width / 2; n; n /= 2) score += __shfl_xor(score, n, width);
            score = fmaf(score, scale, bias);
            if (score == -INFINITY) continue;
            // Only one exponential is needed when the maximum changes or stays
            // fixed. Empty states start at (-inf, 0, 0), so their old weight is 0.
            const float old = high[r];
            const float a = score > old ? expf(old - score) : 1.f;
            const float w = score > old && score != INFINITY ? 1.f : expf(score - fmaxf(old, score));
            high[r] = fmaxf(old, score);
            mass[r] = fmaf(mass[r], a, w);
            #pragma unroll
            for (int j = 0; j < nv; ++j) acc[r][j] = fmaf(val[j], w, acc[r][j] * a);
        }
    }

    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (first + r >= queries) continue;
        float top = high[r];
        #pragma unroll
        for (int n = width; n < 64; n *= 2) top = fmaxf(top, __shfl_xor(top, n, 64));
        float weight = mass[r] == 0.f ? 0.f : high[r] == top ? 1.f : expf(high[r] - top);
        float total = mass[r] * weight;
        #pragma unroll
        for (int n = width; n < 64; n *= 2) total += __shfl_xor(total, n, 64);
        #pragma unroll
        for (int j = 0; j < nv; ++j) {
            acc[r][j] *= weight;
            #pragma unroll
            for (int n = width; n < 64; n *= 2) acc[r][j] += __shfl_xor(acc[r][j], n, 64);
        }
        if constexpr (Waves == 1) {
            if (lane >= width) continue;
            const float inv = total == 0.f ? (Manual ? NAN : 0.f) : 1.f / total;
            #pragma unroll
            for (int j = 0; j < nv; ++j) {
                int d = j * width + x;
                if (d < V) out[r * os.t + d * os.d] = T(acc[r][j] * inv);
            }
        } else {
            static_assert(Rows == 1);
            __shared__ float maxima[Waves], masses[Waves], numerators[Waves][V];
            if (lane == 0) { maxima[wave] = top; masses[wave] = total; }
            if (lane < width) {
                #pragma unroll
                for (int j = 0; j < nv; ++j) {
                    int d = j * width + x;
                    if (d < V) numerators[wave][d] = acc[r][j];
                }
            }
            __syncthreads();
            for (int d = threadIdx.x; d < V; d += Waves * 64) {
                float m = -INFINITY, z = 0.f, sum = 0.f;
                #pragma unroll
                for (int i = 0; i < Waves; ++i) m = fmaxf(m, maxima[i]);
                #pragma unroll
                for (int i = 0; i < Waves; ++i) {
                    float w = masses[i] == 0.f ? 0.f : maxima[i] == m ? 1.f : expf(maxima[i] - m);
                    z = fmaf(masses[i], w, z);
                    sum = fmaf(numerators[i][d], w, sum);
                }
                out[d * os.d] = T(z == 0.f ? (Manual ? NAN : 0.f) : sum / z);
            }
        }
    }
}

template<class T, int N>
__device__ __forceinline__ LanePacket<T, N> decode_load(const T* src) {
    LanePacket<T, N> p;
    __builtin_memcpy(&p, __builtin_assume_aligned(src, alignof(LanePacket<T, N>)), sizeof(p));
    return p;
}

// Per lane: one vector for each 128 channels and an optional 64-channel
// tail. The 192-wide case needs just two loads rather than three.
template<class T, int D>
struct QueryFragment {
    T x[D / 16];
    __device__ __forceinline__ void load(const T* row, int lane) {
        #pragma unroll
        for (int i = 0; i < D / 128; ++i) {
            auto p = decode_load<T, 8>(row + i * 128 + lane * 8);
            __builtin_memcpy(x + i * 8, &p, sizeof(p));
        }
        if constexpr (D % 128) {
            auto p = decode_load<T, 4>(row + D - 64 + lane * 4);
            __builtin_memcpy(x + D / 16 - 4, &p, sizeof(p));
        }
    }
};

// Constant strides cost no kernel arguments or runtime 64-bit multiplies.
template<int64_t B, int64_t H, int64_t T, int64_t D>
struct StaticStride4 {
    static constexpr int64_t b = B, h = H, t = T, d = D;
    constexpr operator Stride4() const { return {B, H, T, D}; }
};

__device__ __forceinline__ float attention_exp(float x) {
#if defined(__gfx942__)
    // Only used for normalized scores in the 16-bit output path.
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
#else
    return expf(x);
#endif
}

// Split V across CTAs to trade QK reuse for parallel work. A 16-lane
// group owns a key. Each wave fetches all of its page IDs in one load,
// then issues independent K and V loads before starting the dot products.
// With enough concurrent queries, share those loads across adjacent GQA
// heads. Only a live interval (no per-head mask or sinks) can be shared.
template<class T, class Mask, int D, int V, bool Manual, int Slots, int Channels, int Waves, int Group,
         int Window, int Heads, class Slot, class O, class Q, class K, class Val, class M, class S>
__global__ void attention_short_kernel(T* out, const T* q, const T* k, const T* v,
                                       const Mask* mask, const float* sink, const Slot* slots,
                                       int capacity, O os, Q qs, K ks, Val vs, M ms, S ss,
                                       int heads_per_kv, int queries, int keys, float scale) {
    constexpr int width = 16, channels = Channels, waves = Waves;
    static_assert(waves <= 16 && Slots * 4 <= 64);
    static_assert(Heads == 1 || (Window >= 0 && !Manual && Group > 0 && Group % Heads == 0));
    constexpr int nv = channels / width;
    const int tid = threadIdx.x, lane = tid % 64, x = lane % width, wave = tid / 64;
    const int d0 = (blockIdx.x % (V / channels)) * channels, b = blockIdx.z, h = blockIdx.y * Heads;
    const int r = blockIdx.x / (V / channels), kh = h / (Group ? Group : heads_per_kv);
    q += b * qs.b + h * qs.h + r * qs.t;
    k += b * ks.b + kh * ks.h;
    v += b * vs.b + kh * vs.h + d0 + nv * x;
    if (mask) mask += b * ms.b + h * ms.h + r * ms.t;
    if constexpr (Window >= 0) {
        static_assert(std::is_void_v<Slot>);
        int start = key_range<Window>(prefix_end(mask, r, queries, keys), keys);
        k += start * ks.t;
        v += start * vs.t;
        mask = nullptr;
    }

    // Load a contiguous run of mask entries in the same lanes as the slot
    // table. A masked global load inside each unrolled step serializes K/V.
    const int index = wave * (4 * Slots) + lane;
    const int safe = index < keys ? index : 0;
    int64_t raw = 0;
    if constexpr (!std::is_void_v<Slot>) raw = slots[int64_t(b) * keys + safe];
    float lane_bias = 0.f;
    if (mask) {
        const Mask m = mask[safe * ms.d];
        if constexpr (std::is_same_v<Mask, bool>) lane_bias = m ? 0.f : -INFINITY;
        else lane_bias = float(m);
    }
    if (index >= keys) lane_bias = -INFINITY;

    QueryFragment<T, D> query[Heads], key[Slots];
    LanePacket<T, nv> values[Slots];
    float bias[Slots];
    float sink_score = -INFINITY;
    if constexpr (Manual) {
        if (sink && wave == 0) sink_score = sink[b * ss.b + h * ss.h + r * ss.t];
    }
    int slot = 0;
    if constexpr (!std::is_void_v<Slot>) slot = checked_index(raw, capacity, true);
    float top[Heads], total[Heads] = {}, acc[Heads][nv] = {};
    #pragma unroll
    for (int g = 0; g < Heads; ++g) {
        query[g].load(q + g * qs.h, x);
        top[g] = sink_score;
    }
    // Static short masks use one tile. A cursor streams only the live
    // interval, keeping each wave's running softmax state in registers.
    constexpr int tile = waves * 4 * Slots;
    for (int64_t base = 0; ; base += tile) {
        #pragma unroll
        for (int i = 0; i < Slots; ++i) {
            int64_t s = base + tid / width * Slots + i;
            int pos = s < keys ? int(s) : 0;
            if constexpr (!std::is_void_v<Slot>) pos = __shfl(slot, lane / width * Slots + i);
            if constexpr (Window >= 0) bias[i] = s < keys ? 0.f : -INFINITY;
            else bias[i] = __shfl(lane_bias, lane / width * Slots + i);
            key[i].load(k + pos * ks.t, x);
            values[i] = decode_load<T, nv>(v + pos * vs.t);
        }
#if defined(__gfx942__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        #pragma unroll
        for (int g = 0; g < Heads; ++g) {
            float peak = top[g], scores[Slots];
            #pragma unroll
            for (int i = 0; i < Slots; ++i) {
                float dot = 0.f;
                #pragma unroll
                for (int j = 0; j < D / width; ++j)
                    dot = fmaf(float(query[g].x[j]), float(key[i].x[j]), dot);
                dot = reduce16(dot);
                scores[i] = bias[i] == -INFINITY ? -INFINITY : fmaf(dot, scale, bias[i]);
                peak = fmaxf(peak, scores[i]);
            }
            #pragma unroll
            for (int n = width; n < 64; n *= 2) peak = fmaxf(peak, __shfl_xor(peak, n, 64));
            if constexpr (Window >= 0) {
                if (base && top[g] != peak) {
                    float rescale = attention_exp(top[g] - peak);
                    total[g] *= rescale;
                    #pragma unroll
                    for (int j = 0; j < nv; ++j) acc[g][j] *= rescale;
                }
            }
            top[g] = peak;
            if constexpr (Manual) {
                if (!base && tid < width && sink_score != -INFINITY) total[g] = attention_exp(sink_score - peak);
            }
            #pragma unroll
            for (int i = 0; i < Slots; ++i) {
                if (scores[i] != -INFINITY) {
                    const float w = attention_exp(scores[i] - peak);
                    total[g] += w;
                    #pragma unroll
                    for (int j = 0; j < nv; ++j) acc[g][j] = fmaf(float(values[i].x[j]), w, acc[g][j]);
                }
            }
        }
        if constexpr (Window < 0 || (Window > 0 && Window <= tile)) break;
        if (base + tile >= keys) break;
    }

    __shared__ float2 stats[Heads][waves];
    __shared__ float numerators[Heads][waves][channels];
    #pragma unroll
    for (int g = 0; g < Heads; ++g) {
        #pragma unroll
        for (int n = width; n < 64; n *= 2) {
            total[g] += __shfl_xor(total[g], n, 64);
            #pragma unroll
            for (int j = 0; j < nv; ++j) acc[g][j] += __shfl_xor(acc[g][j], n, 64);
        }
        if (lane == 0) stats[g][wave] = make_float2(top[g], total[g]);
        if (lane < width) {
            #pragma unroll
            for (int j = 0; j < nv; ++j) numerators[g][wave][x * nv + j] = acc[g][j];
        }
    }
    __syncthreads();
    if (tid < channels * Heads) {
        static_assert(channels * Heads <= waves * 64);
        const int g = tid / channels, d = tid % channels;
        // Compute one exponent per source wave in parallel, then broadcast
        // those factors to all output channels in the consuming wave.
        float2 part = lane < waves ? stats[g][lane] : make_float2(-INFINITY, 0.f);
        float m = reduce16<true>(part.x);
        float w = part.y == 0.f ? 0.f : attention_exp(part.x - m);
        float z = __shfl(reduce16(part.y * w), 0);
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < waves; ++i)
            sum = fmaf(numerators[g][i][d], __shfl(w, i), sum);
        out[b * os.b + (h + g) * os.h + r * os.t + (d0 + d) * os.d] =
            T(z == 0.f ? (Manual ? NAN : 0.f) : sum / z);
    }
}

template<class T, class Mask, int D, int V, bool Manual, class Slot, int FixedKeys, int Group,
         int Window, class O, class Q, class K, class Val, class M, class S>
inline hipError_t attention(T* out, const T* q, const T* k, const T* v, const Mask* mask,
                      const float* sink, const Slot* slots, int capacity,
                      O os, Q qs, K ks, Val vs, M ms, S ss,
                      int batch, int heads, int kv_heads, int queries, int keys,
                      float scale, bool causal, int* choices, hipStream_t stream) {
    static_assert(D >= 1 && D <= 256 && V >= 1 && V <= 256);
    if constexpr (sizeof(T) == 2 && D % 64 == 0 && V % 32 == 0 && FixedKeys >= 0) {
        if (queries <= 16 && !causal && (Window >= 0 || (keys >= 32 && keys <= 256)) &&
            qs.d == 1 && ks.d == 1 && vs.d == 1 &&
            !((qs.b | qs.h | qs.t | ks.b | ks.h | ks.t | vs.b | vs.h | vs.t) & 7) &&
            !((uintptr_t(q) | uintptr_t(k) | uintptr_t(v)) & 15)) {
            auto launch = [&](auto waves, auto count, auto channels, auto shared) {
                constexpr int W = decltype(waves)::value, C = decltype(channels)::value, H = decltype(shared)::value;
                const dim3 grid(queries * (V / C), heads / H, batch);
                attention_short_kernel<T, Mask, D, V, Manual, decltype(count)::value, C, W, Group, Window, H>
                    <<<grid, 64 * W, 0, stream>>>(out, q, k, v, mask, sink, slots, capacity,
                        os, qs, ks, vs, ms, ss, heads / kv_heads, queries, keys, scale);
                return hipGetLastError();
            };
            constexpr std::integral_constant<int, 1> single{};
            if constexpr (FixedKeys > 0) {
                // Each wave handles four groups. Balance static lengths across
                // up to 12 waves to avoid a nearly empty final iteration.
                constexpr int count = (FixedKeys + 47) / 48;
                constexpr int waves = (FixedKeys + 4 * count - 1) / (4 * count);
                auto run = [&](auto c) {
                    return launch(std::integral_constant<int, waves>{}, std::integral_constant<int, count>{}, c, single);
                };
                constexpr bool pair = Window >= 0 && !Manual && D == 128 && V == 128 && Group > 0 && Group % 2 == 0;
                constexpr bool quad = pair && Group % 4 == 0;
                auto candidate = [&](int channels) {
                    // Negative modes count heads sharing the full value tile.
                    // Spend the register budget on more keys for pairs and
                    // more running softmax states for groups of four.
                    if constexpr (pair) {
                        constexpr std::integral_constant<int, 8> w{};
                        constexpr std::integral_constant<int, 128> c{};
                        if (channels == -2)
                            return launch(w, std::integral_constant<int, 3>{}, c, std::integral_constant<int, 2>{});
                        if constexpr (quad)
                            if (channels == -4)
                                return launch(w, std::integral_constant<int, 2>{}, c, std::integral_constant<int, 4>{});
                    }
                    if constexpr (V % 128 == 0)
                        if (channels == 128) return run(std::integral_constant<int, 128>{});
                    if constexpr (V % 64 == 0)
                        if (channels == 64) return run(std::integral_constant<int, 64>{});
                    return run(std::integral_constant<int, 32>{});
                };
                int* slot = choices ? choices + queries - 1 : nullptr;
                if constexpr (V % 128 == 0) {
                    int work = batch * heads * queries;
                    const int modes[] = {work > 160 ? 128 : 64, work > 160 ? 64 : 128, 32, -2, -4};
                    return tune(modes, slot, stream, candidate, 3 + (work >= 256 ? pair + quad : 0));
                } else if constexpr (V % 64 == 0) {
                    constexpr int modes[] = {64, 32};
                    return tune(modes, slot, stream, candidate);
                } else return candidate(32);
            } else {
                // A changing KV length must not reuse a static-length winner.
                constexpr std::integral_constant<int, 8> waves{};
                constexpr std::integral_constant<int, V % 64 == 0 ? 64 : 32> channels{};
                if (keys <= 64) return launch(waves, std::integral_constant<int, 2>{}, channels, single);
                if (keys <= 128) return launch(waves, std::integral_constant<int, 4>{}, channels, single);
                return launch(waves, std::integral_constant<int, 8>{}, channels, single);
            }
        }
    }
    if (Window >= 0 || (queries == 1 && keys >= 32 && !causal)) {
        attention_rows_kernel<T, Mask, D, V, Manual, 1, 8, Window><<<dim3(queries, heads, batch), 512, 0, stream>>>(
            out, q, k, v, mask, sink, slots, capacity, os, qs, ks, vs, ms, ss, heads, kv_heads, queries, keys, scale, causal);
    } else {
        attention_rows_kernel<T, Mask, D, V, Manual, 2, 1, -1><<<dim3(1 + (queries - 1) / 2, heads, batch), 64, 0, stream>>>(
            out, q, k, v, mask, sink, slots, capacity, os, qs, ks, vs, ms, ss, heads, kv_heads, queries, keys, scale, causal);
    }
    return hipGetLastError();
}
