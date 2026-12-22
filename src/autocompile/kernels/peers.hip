// One workgroup exchanges a short BF16 vector on a fully connected xGMI
// island. Each atomic word contains both payload and readiness, so observing
// the epoch is sufficient: no cross-device ordering between addresses.
struct PeerGroup {
    uint64_t* buffers[8];
    int rank;
};

namespace peer {
constexpr int max_words = 4096 / 2;
constexpr int counters = 512;
template<int N>
constexpr int waves = N <= 512 ? 1 : N <= 2048 ? 4 : 8;

template<int TP>
__device__ __forceinline__ void receive(uint64_t* src, unsigned epoch, uint64_t (&words)[TP][4]) {
    // Issue the entire receive window before consuming an epoch. Waiting on
    // each dword pair separately serializes TP * 4 cache round trips.
    for (unsigned spin = 0; ; ++spin) {
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                words[p][i] = __hip_atomic_load(src + p*max_words + i*counters,
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __builtin_amdgcn_sched_barrier(0);
        bool ready = true;
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) ready &= unsigned(words[p][i] >> 32) == epoch;
        }
        if (ready) return;
        if (spin >= 4096) __builtin_amdgcn_s_sleep(8);
        if (spin == 100000000) {
            assert(false && "AutoCompile timed out waiting for a tensor-parallel rank");
            __builtin_trap();
        }
    }
}

template<int TP>
__device__ __forceinline__ void publish(PeerGroup group, int base, uint64_t epoch, unsigned packet) {
    #pragma unroll
    for (int p = 0; p < TP; ++p)
        __hip_atomic_store(group.buffers[p] + base + group.rank*max_words, (epoch << 32) | packet,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// A producer block owns four adjacent *mailbox* entries. Remap its
// weight rows so a rank may use any producer without changing the wire
// format. Only the consumer advances counters, after all CTAs have sent.
template<int N>
__device__ __forceinline__ int column(int c) {
    int pair = c / 2;
    return (pair % (N/8)) * 8 + (pair / (N/8)) * 2 + (c & 1);
}

template<int TP, int N>
__device__ __forceinline__ void send(PeerGroup group, int pair, unsigned packet) {
    int lane = pair % (N/8), plane = pair / (N/8);
    uint64_t epoch = group.buffers[group.rank][lane] + 1;
    int base = counters + (epoch & 1) * TP * max_words + lane + plane*counters;
    publish<TP>(group, base, epoch, packet);
}

template<int TP, int N, int K, bool Aligned>
__global__ __launch_bounds__(512) void project_packets(PeerGroup group, const bf16* x, const bf16* w) {
#if defined(__gfx942__)
    const int t = threadIdx.x;
    const int col = column<N>(blockIdx.x * 8 + t / 64);
    float sum, unused;
    vector_dots<bf16,Act::Linear,K,64,false,Aligned>(x, w, nullptr, col, sum, unused);
    __shared__ bf16 dots[8];
    if (!(t % 64)) dots[t / 64] = bf16(sum);
    __syncthreads();
    if (t < 4) {
        unsigned packet;
        __builtin_memcpy(&packet, dots + 2*t, 4);
        send<TP,N>(group, blockIdx.x * 4 + t, packet);
    }
#endif
}

// Two-rank, full-width stripes have no partial waves. Publish a local packet
// array with one system-scope release per CTA, then read the other rank's
// array after its release. A peer cannot publish epoch e+2 (and overwrite e)
// until it acquires e+1, which follows the entire previous kernel on stream.
using Words = unsigned __attribute__((ext_vector_type(4)));
__device__ __forceinline__ Words swap_stripe(uint64_t* local, uint64_t* remote, Words mine) {
    const uint64_t epoch = local[0] + 1;
    const int offset = counters + (epoch & 1) * (max_words/2) + 2*threadIdx.x;
    __builtin_memcpy(__builtin_assume_aligned(local + offset, 16), &mine, 16);
    __syncthreads();
    if (!threadIdx.x) {
        local[0] = epoch;
        // A faster peer can publish e+1 before we observe e. Keep the
        // readiness word paired with its packet, not shared between slots.
        const int flag = 1 + (epoch & 1);
        __hip_atomic_store(remote + flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        for (unsigned spin = 0; ; ++spin) {
            if (__hip_atomic_load(local + flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == epoch) break;
            if (spin >= 4096) __builtin_amdgcn_s_sleep(8);
            if (spin == 100000000) {
                assert(false && "AutoCompile timed out waiting for a tensor-parallel rank");
                __builtin_trap();
            }
        }
    }
    __syncthreads();
    Words their;
    __builtin_memcpy(&their, __builtin_assume_aligned(remote + offset, 16), 16);
    return their;
}

// Resolve the local pointer on the host. A device lookup by rank otherwise
// serializes two scalar reads before the first epoch load on every exchange.
template<int TP, int N, int Norm, bool Weighted, bool Posted, bool Striped = false>
__global__ void exchange(PeerGroup group, uint64_t* local, bf16* out, bf16* skip,
                         const bf16* input, const bf16* residual, const bf16* weight, float eps) {
    static_assert(N > 0 && N <= 4096 && N % 8 == 0);
    int lane = threadIdx.x, col = lane * 8;
    // One independent mailbox per stripe. Match purely by flat offset even
    // if ranks use different views, and never wait on a different stripe.
    constexpr bool direct = Striped && TP == 2;
    constexpr int tagged = counters + 2*TP*max_words;
    const int stripe = direct ? tagged + blockIdx.x * (counters + max_words) : Striped ? blockIdx.x * tagged : 0;
    if constexpr (Striped) {
        static_assert(!Posted && N == 4096);
        local += stripe;
        input += blockIdx.x * N;
        out += blockIdx.x * N;
        if (skip) skip += blockIdx.x * N;
        if constexpr (Norm) residual += blockIdx.x * N;
    }
    float sum = 0.f;
    NormPacket<bf16> raw, gamma;
    if (col < N) {
        NormPacket<bf16> add;
        if constexpr (Norm) {
            add = load_packet<NormPacket<bf16>>(residual + col);
            if constexpr (Weighted) gamma = load_packet<NormPacket<bf16>>(weight + col);
        }
        float values[8] = {};
        if constexpr (direct) {
            Words mine = load_packet<Words>(input + col);
            Words their = swap_stripe(local, group.buffers[1 - group.rank] + stripe, mine);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                values[2*i] = __uint_as_float(mine[i] << 16) + __uint_as_float(their[i] << 16);
                values[2*i+1] = __uint_as_float(mine[i] & 0xffff0000u) + __uint_as_float(their[i] & 0xffff0000u);
            }
        } else {
            // Per-lane epochs allow different widths to share the allocation.
            uint64_t epoch = ++local[lane];
            int base = counters + (epoch & 1) * TP * max_words + lane;
            if constexpr (!Posted) {
                Words packet = load_packet<Words>(input + col);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    publish<TP>(group, stripe + base + i*counters, epoch, packet[i]);
            }
            uint64_t incoming[TP][4];
            receive(local + base, unsigned(epoch), incoming);
            // Sum in rank order everywhere so all peers select the same routes.
            #pragma unroll
            for (int p = 0; p < TP; ++p) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned word = unsigned(incoming[p][i]);
                    values[2*i] += __uint_as_float(word << 16);
                    values[2*i+1] += __uint_as_float(word & 0xffff0000u);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            raw.val[i] = bf16(values[i]);
            if constexpr (Norm) {
                raw.val[i] = bf16(float(raw.val[i]) + float(add.val[i]));
                float x = float(raw.val[i]);
                sum += x * x;
            }
        }
        if (skip) __builtin_memcpy(skip + col, &raw, 16);
    }
    if constexpr (Norm) {
        __shared__ float stats[8];
        sum = reduce16(sum);
        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);
        if (!(lane & 63)) stats[lane/64] = sum;
        __syncthreads();
        sum = stats[lane % waves<N>];
        #pragma unroll
        for (int d = waves<N>/2; d; d >>= 1) sum += __shfl_xor(sum, d);
        float inv = rsqrtf(sum / N + eps);
        if (col >= N) return;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = float(raw.val[i]) * inv;
            if constexpr (Norm == 2) x = float(bf16(x));
            if constexpr (Weighted) x *= float(gamma.val[i]);
            raw.val[i] = bf16(x);
        }
    }
    if (col < N) __builtin_memcpy(out + col, &raw, 16);
}
} // namespace peer

template<int TP, int Size, int Norm, int K, bool Weighted>
inline hipError_t peer_sum(const void* group, bf16* out, bf16* skip, const bf16* input,
                           const bf16* w, const bf16* residual, const bf16* weight, float eps, hipStream_t stream) {
    constexpr int N = Size > 4096 ? 4096 : Size, blocks = Size / N;
    static_assert(Size % N == 0 && blocks <= 32);
    constexpr int threads = 64 * peer::waves<N>;
    auto peers = *static_cast<const PeerGroup*>(group);
    if constexpr (K) {
        if (norm_aligned(input, w))
            peer::project_packets<TP,N,K,true><<<N/8,512,0,stream>>>(peers,input,w);
        else
            peer::project_packets<TP,N,K,false><<<N/8,512,0,stream>>>(peers,input,w);
        if (auto err = hipGetLastError()) return err;
    }
    peer::exchange<TP,N,Norm,Weighted,K != 0,(blocks > 1)><<<blocks,threads,0,stream>>>(
        peers,peers.buffers[peers.rank],out,skip,input,residual,weight,eps);
    return hipGetLastError();
}
