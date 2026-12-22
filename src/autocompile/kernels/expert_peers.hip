// A block computes eight BF16 columns across all selected experts. Pair
// neighboring columns in a wave before publishing the consumer's wire format.
template<int TP, int H, class P>
__global__ __launch_bounds__(1024) void expert_packets(PeerGroup group, mx4::Args p) {
    int t = threadIdx.x;
    int col = peer::column<H>(blockIdx.x * 8 + (t / P::lanes) % 8);
    bf16 y = P::template down_tile<8>(p, 0, col);
    if (t < 8) {
        unsigned word = __float_as_uint(float(y));
        unsigned other = __shfl_xor(word, 1);
        if (!(t & 1)) peer::send<TP,H>(group, blockIdx.x * 4 + t/2, (word >> 16) | other);
    }
}

template<int TP, int H, int I, int E, int Top, int Norm, bool Weighted>
inline hipError_t expert_peer_sum(const void* group, bf16* out, bf16* skip, const bf16* x,
        const bf16* router, const float* correction, const uint8_t* gu, const uint8_t* gs,
        const uint8_t* down, const uint8_t* ds, float* scores, int64_t* ids, float* probs,
        bf16* act, const bf16* residual, const bf16* weight, float eps, hipStream_t stream) {
    using P = mx4::Plan<H,I,E,Top,0>;
    constexpr int threads = 8 * Top * P::lanes;
    static_assert(threads <= 1024 && H % 8 == 0);
    mx4::Args p{nullptr,x,router,correction,gu,gs,down,ds,scores,ids,probs,act,nullptr,1,
                nullptr,nullptr,nullptr,0.f};
    if (auto err = mx4::activate<P>(p, stream)) return err;
    auto peers = *static_cast<const PeerGroup*>(group);
    expert_packets<TP,H,P><<<H/8,threads,0,stream>>>(peers,p);
    if (auto err = hipGetLastError()) return err;
    peer::exchange<TP,H,Norm,Weighted,true><<<1,64*peer::waves<H>,0,stream>>>(
        peers,peers.buffers[peers.rank],out,skip,nullptr,residual,weight,eps);
    return hipGetLastError();
}
