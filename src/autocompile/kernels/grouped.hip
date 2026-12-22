namespace mx4 {
// Reuse router weights across tokens. Keep FP32 through sigmoid and top-k.
template<int H, int E, int Tile>
__global__ void route_tiles(Args p) {
#if defined(__gfx942__)
    constexpr int waves = 4;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int r = blockIdx.x * Tile + lane % Tile, c = blockIdx.y * Tile + lane % Tile;
    ProjectionAcc dot{};
    #pragma unroll 4
    for (int i = 0; i < H; i += waves*64/Tile*8) {
        int k = i + (threadIdx.x / Tile)*8;
        auto x = r < p.rows ? load_projection(p.x + int64_t(r)*H + k) : ProjectionPack{};
        auto w = c < E ? load_packet<ProjectionPack>(p.router + int64_t(c)*H + k) : ProjectionPack{};
        dot = multiply_pack<bf16,Tile>(x,w,dot);
    }
    if constexpr (Tile == 4) {
        // Small batches: split K across the wave's 16 independent 4x4
        // products so even a narrow router has enough parallel blocks.
        float value = scatter4(dot, lane);
        value += __shfl_xor(value, 16);
        value += __shfl_xor(value, 32);
        __shared__ float sum[waves][16];
        if (lane < 16) sum[wave][lane] = value;
        __syncthreads();
        int row = blockIdx.x * 4 + lane / 4;
        if (wave || lane >= 16 || c >= E || row >= p.rows) return;
        value = (value + sum[1][lane]) + (sum[2][lane] + sum[3][lane]);
        p.scores[int64_t(row)*E + c] = 1.f / (1.f + expf(-value));
    } else {
        __shared__ ProjectionAcc sum[waves][64];
        sum[wave][lane] = dot;
        __syncthreads();
        if (wave || c >= E) return;
        dot = (dot + sum[1][lane]) + (sum[2][lane] + sum[3][lane]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = blockIdx.x * 16 + lane/16 * 4 + i;
            if (row < p.rows) p.scores[int64_t(row)*E + c] = 1.f / (1.f + expf(-dot[i]));
        }
    }
#endif
}

// Reuse the dead router scores. The table takes at most 1 + 3*rows*Top
// words: a tile count, two words per tile, and one slot per live route.
// Never move probabilities: the final weighted sum stays in top-k order.
template<int E, int Top, int Rows>
__global__ void group_slots(int* table, const int64_t* ids, int rows) {
    constexpr int waves = (E + 63) / 64;
    __shared__ int counts[E], starts[E];
    __shared__ int2 totals[waves];
    const int t = threadIdx.x, lane = t % 64, wave = t / 64;
    const int count = rows * Top;
    if (t < E) counts[t] = 0;
    __syncthreads();
    for (int i = t; i < count; i += blockDim.x) atomicAdd(counts + ids[i], 1);
    __syncthreads();
    const int n = t < E ? counts[t] : 0, tiles = (n + Rows - 1) / Rows;
    int end = n, tile = tiles;
    #pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        int a = __shfl_up(end, d), b = __shfl_up(tile, d);
        if (lane >= d) { end += a; tile += b; }
    }
    if (lane == 63) totals[wave] = make_int2(end, tile);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < waves - 1; ++i) {
        if (i < wave) { end += totals[i].x; tile += totals[i].y; }
    }
    if (t == E - 1) table[0] = tile;
    if (t < E) {
        starts[t] = end - n;
        counts[t] = 0;
        for (int j = 0; j < tiles; ++j) {
            int* header = table + 1 + count + 2*(tile - tiles + j);
            header[0] = t | (min(Rows, n - j*Rows) << 16);
            header[1] = end - n + j*Rows;
        }
    }
    __syncthreads();
    for (int i = t; i < count; i += blockDim.x) {
        int expert = ids[i], pos = atomicAdd(counts + expert, 1);
        table[1 + starts[expert] + pos] = i;
    }
}

#if defined(__gfx942__)
// Each E8M0 exponent covers 32 nibbles. Build the two bytes of the eight
// BF16 magnitudes once per group, then unpack eight signed weights per
// packet with byte permutes. The four exceptional ranges include BF16
// subnormals, overflow to infinity and the reserved NaN scale.
struct ScaleTable {
    unsigned hi0, hi1, lo0, lo1;
    __device__ explicit ScaleTable(unsigned s) {
        unsigned base = (s >> 1) * 0x01010101u, odd = s & 1;
        hi0 = (base & 0xffffff00u) - ((1-odd) << 8);
        hi1 = base + 0x01010000u + odd * 0x101u;
        lo0 = 0x40008000u ^ (odd * 0x80808000u);
        lo1 = 0x4000c080u ^ (odd * 0x80808080u);
        if (__builtin_expect(s - 2u > 250u, 0)) {
            if (s == 255) {
                hi0 = hi1 = 0x7f7f7f7fu;
                lo0 = lo1 = 0xc0c0c0c0u;
            } else if (s < 2) {
                hi0 = 0;
                hi1 = s ? 0x01010101u : 0x01010000u;
                lo0 = s ? 0xc0804000u : 0x60402000u;
            } else {
                hi1 = 0x7f7f7f7fu;
                lo1 = s == 253 ? 0x80804000u : 0x80808080u;
            }
        }
    }

    __device__ ProjectionPack convert(unsigned bits) const {
        unsigned a = bits & 0x07070707, b = (bits >> 4) & 0x07070707;
        unsigned l = __builtin_amdgcn_perm(lo1, lo0, a), r = __builtin_amdgcn_perm(lo1, lo0, b);
        unsigned m = __builtin_amdgcn_perm(hi1, hi0, a) | ((bits & 0x08080808) << 4);
        unsigned n = __builtin_amdgcn_perm(hi1, hi0, b) | (bits & 0x80808080);
        unsigned l0 = __builtin_amdgcn_perm(r,l,0x05010400), l1 = __builtin_amdgcn_perm(r,l,0x07030602);
        unsigned h0 = __builtin_amdgcn_perm(n,m,0x05010400), h1 = __builtin_amdgcn_perm(n,m,0x07030602);
        Inputs u{__builtin_amdgcn_perm(h0,l0,0x05010400), __builtin_amdgcn_perm(h0,l0,0x07030602),
                 __builtin_amdgcn_perm(h1,l1,0x05010400), __builtin_amdgcn_perm(h1,l1,0x07030602)};
        return __builtin_bit_cast(ProjectionPack, u);
    }
};
#endif

template<int K, int N, int Top, int Rows, int Cols, int Waves, bool Gate>
__global__ __launch_bounds__(Waves*64) void grouped_dots(bf16* out, const bf16* in, const uint8_t* weights,
        const uint8_t* exps, const int* table, int slots) {
#if defined(__gfx942__)
    constexpr int stride = Waves*128, nc = Cols/16, banks = Gate ? 2 : 1;
    static_assert(K % stride == 0 && N % Cols == 0);
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64, sub = lane % 16;
    const int col = blockIdx.x * Cols + sub;
    __shared__ ProjectionAcc part[Waves][Rows/16][nc][banks][64];
    for (int block = blockIdx.y; block < table[0]; block += gridDim.y) {
        const int* header = table + 1 + slots + 2*block;
        const int expert = header[0] & 65535, count = header[0] >> 16;
        // A popular expert benefits from more rows per weight load. Do
        // not pay for the full tile on sparse routes in that same batch.
        auto apply = [&](auto extent) {
            constexpr int nr = decltype(extent)::value / 16;
            const int64_t index = int64_t(expert) * (banks*N) + col;
            const uint8_t* w = weights + index*(K/2);
            const uint8_t* scales = exps + index*(K/32);
            int slot[nr];
            #pragma unroll
            for (int r = 0; r < nr; ++r)
                slot[r] = sub + r*16 < count ? table[1 + header[1] + sub + r*16] : 0;
            ProjectionAcc dots[nr][nc][banks]{};
            #pragma unroll 1
            for (int start = 0; start < K; start += stride) {
                int k = (start + (threadIdx.x / 16)*32 + blockIdx.x*128) % K;
                Inputs packet[nc][banks];
                unsigned exp[nc][banks];
                #pragma unroll
                for (int n = 0; n < nc; ++n) {
                    #pragma unroll
                    for (int i = 0; i < banks; ++i) {
                        int64_t off = int64_t(n*16 + i*N)*K + k;
                        __builtin_memcpy(&packet[n][i], __builtin_assume_aligned(w + off/2, 16), 16);
                        exp[n][i] = scales[off/32];
                    }
                }
                ProjectionPack x[nr][4];
                #pragma unroll
                for (int r = 0; r < nr; ++r) {
                    auto p = in + int64_t(Gate ? slot[r]/Top : slot[r])*K + k;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) x[r][j] = load_projection(p + 8*j);
                }
                #pragma unroll
                for (int n = 0; n < nc; ++n) {
                    #pragma unroll
                    for (int i = 0; i < banks; ++i) {
                        ScaleTable scale(exp[n][i]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            auto frag = scale.convert(packet[n][i][j]);
                            #pragma unroll
                            for (int r = 0; r < nr; ++r)
                                dots[r][n][i] = multiply_pack<bf16,16>(x[r][j], frag, dots[r][n][i]);
                        }
                    }
                }
            }
            if constexpr (Waves > 1) {
                #pragma unroll
                for (int r = 0; r < nr; ++r) {
                    #pragma unroll
                    for (int n = 0; n < nc; ++n) {
                        #pragma unroll
                        for (int i = 0; i < banks; ++i) part[wave][r][n][i][lane] = dots[r][n][i];
                    }
                }
                __syncthreads();
                if (!wave) {
                    #pragma unroll
                    for (int j = 1; j < Waves; ++j) {
                        #pragma unroll
                        for (int r = 0; r < nr; ++r) {
                            #pragma unroll
                            for (int n = 0; n < nc; ++n) {
                                #pragma unroll
                                for (int i = 0; i < banks; ++i) dots[r][n][i] += part[j][r][n][i][lane];
                            }
                        }
                    }
                }
            }
            if (!wave) {
                #pragma unroll
                for (int r = 0; r < nr; ++r) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = lane/16*4 + i, target = __shfl(slot[r], row);
                        #pragma unroll
                        for (int n = 0; n < nc; ++n) {
                            auto v = dots[r][n];
                            if (r*16 + row < count)
                                out[int64_t(target)*N + col + n*16] = Gate ? gate_product(v[0][i], v[1][i]) : bf16(v[0][i]);
                        }
                    }
                }
            }
        };
        if constexpr (Rows > 16) {
            if (count <= Rows/2) apply(std::integral_constant<int, Rows/2>{});
            else apply(std::integral_constant<int, Rows>{});
        } else apply(std::integral_constant<int, Rows>{});
        if constexpr (Waves > 1) __syncthreads();
    }
#endif
}

template<int H, int I, int E, int Top, int Rows, int Cols, int Gate, int Down>
inline hipError_t grouped(Args p, hipStream_t stream) {
    int* table = reinterpret_cast<int*>(p.scores);
    int slots = p.rows * Top, active = slots < E ? slots : E;
    int blocks = active + (slots-active)/Rows;
    auto grid = [&](int n) {
        // Cap empty workgroups when all the tokens choose just a few experts.
        int x = n / Cols, y = x > 4096 ? 1 : 4096/x;
        return dim3(x, blocks < y ? blocks : y);
    };
    group_slots<E,Top,Rows><<<1,64*((E+63)/64),0,stream>>>(table,p.ids,p.rows);
    if (auto err = hipGetLastError()) return err;
    grouped_dots<H,I,Top,Rows,Cols,Gate,true><<<grid(I),Gate*64,0,stream>>>(p.act,p.x,p.gu,p.gs,table,slots);
    if (auto err = hipGetLastError()) return err;
    grouped_dots<I,H,Top,Rows,Cols,Down,false><<<grid(H),Down*64,0,stream>>>(p.part,p.act,p.down,p.ds,table,slots);
    return hipGetLastError();
}
} // namespace mx4

template<int H, int I, int E, int Top, int Norm>
inline hipError_t grouped_moe(bf16* out, const bf16* x, const bf16* router,
        const float* correction, const uint8_t* gu, const uint8_t* gs,
        const uint8_t* down, const uint8_t* ds, float* scores, int64_t* ids,
        float* probs, bf16* act, bf16* part, int rows, const bf16* residual,
        const bf16* norm, bf16* skip, float eps, int* choices, hipStream_t stream) {
    static_assert(E > 3*Top);
    using P = mx4::Plan<H,I,E,Top,Norm>;
    if (rows <= 1 || int64_t(rows)*Top*3 >= INT32_MAX ||
            ((uintptr_t(x) | uintptr_t(gu) | uintptr_t(down)) & 15))
        return mxfp4_moe<H,I,E,Top,Norm>(out,x,router,correction,gu,gs,down,ds,scores,ids,probs,act,part,
                                         rows,residual,norm,skip,eps,rows == 1 ? choices : nullptr,stream);
    mx4::Args p{out,x,router,correction,gu,gs,down,ds,scores,ids,probs,act,part,rows,residual,norm,skip,eps};
    if (rows > 64) {
        mx4::route_tiles<H,E,16><<<dim3((rows+15)/16,(E+15)/16),256,0,stream>>>(p);
        if (auto err = hipGetLastError()) return err;
    } else if (rows >= 16 && H >= 2048) {
        mx4::route_tiles<H,E,4><<<dim3((rows+3)/4,(E+3)/4),256,0,stream>>>(p);
        if (auto err = hipGetLastError()) return err;
    } else if (auto err = mx4::launch<P,0>(p, stream)) return err;
    if (auto err = mx4::launch<P,1>(p, stream)) return err;
    auto launch = [&](int mode) {
        if (mode == 4) return mx4::grouped<H,I,E,Top,16,32,8,4>(p,stream);
        if (mode == 5) return mx4::grouped<H,I,E,Top,16,32,4,2>(p,stream);
        if (mode == 6) return mx4::grouped<H,I,E,Top,32,64,2,1>(p,stream);
        if (mode == 7) return mx4::grouped<H,I,E,Top,64,64,1,1>(p,stream);
        return mx4::grouped<H,I,E,Top,32,32,4,2>(p,stream);
    };
    auto slot = row_choice(choices, rows);
    auto err = rows <= 16 ? tune({4,5},slot,stream,launch) :
               rows <= 64 ? tune({5,8,4},slot,stream,launch) : tune({6,7,8},slot,stream,launch);
    if (err) return err;
    return mx4::launch<P,4>(p,stream);
}
