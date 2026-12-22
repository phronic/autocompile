#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace autocompile {
using bf16 = hip_bfloat16;
using f16 = _Float16;
struct Stride4 { int64_t b, h, t, d; };

__device__ __forceinline__ float fast_silu(float x) {
    return x * __builtin_amdgcn_rcpf(1.f + expf(-x));
}

// Opus activation kernels truncate BF16 on CDNA through gfx94x. Newer
// CDNA hardware converts directly, rounding to nearest like hip_bfloat16.
__device__ __forceinline__ float activation_bf16(float x) {
#if defined(__gfx950__)
    return x;
#else
    return __uint_as_float(__float_as_uint(x) & 0xffff0000u);
#endif
}

// Round two FP32 results to BF16 (nearest, ties to even), packing their
// high halves directly into one register. Used for BF16 arithmetic and
// normalized probabilities; BF16 NaNs already have zero low payload bits.
__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) {
    auto round = [](float x) {
        unsigned b = __float_as_uint(x);
        return b + 0x7fffu + ((b >> 16) & 1u);
    };
    return __builtin_amdgcn_perm(round(hi), round(lo), 0x07060302);
}

template<class T, int N>
struct alignas(sizeof(T) * N) LanePacket { T x[N]; };

// A contiguous PyTorch view need not begin on a packet boundary. Keep the
// vector instruction for ordinary storage and handle narrow() offsets too.
template<class T, class U>
__device__ __forceinline__ T load_packet(const U* src) {
    T bits;
    if ((uintptr_t(src) & (alignof(T) - 1)) == 0)
        __builtin_memcpy(&bits, __builtin_assume_aligned(src, alignof(T)), sizeof(bits));
    else
        __builtin_memcpy(&bits, src, sizeof(bits));
    return bits;
}

template<class T, class U>
__device__ __forceinline__ void store_packet(U* dst, const T& bits) {
    if ((uintptr_t(dst) & (alignof(T) - 1)) == 0)
        __builtin_memcpy(__builtin_assume_aligned(dst, alignof(T)), &bits, sizeof(bits));
    else
        __builtin_memcpy(dst, &bits, sizeof(bits));
}

// Keep reductions inside a DPP row off the LDS permute path.
template<bool Max = false>
__device__ __forceinline__ float reduce16(float v) {
    auto combine = [](float a, float b) { return Max ? fmaxf(a, b) : a + b; };
#if defined(__gfx942__)
    auto rotate = [](float x, auto ctl) {
        return __int_as_float(__builtin_amdgcn_mov_dpp(
            __float_as_int(x), decltype(ctl)::value, 15, 15, true));
    };
    v = combine(v, rotate(v, std::integral_constant<int, 0xb1>{}));
    v = combine(v, rotate(v, std::integral_constant<int, 0x4e>{}));
    v = combine(v, rotate(v, std::integral_constant<int, 0x124>{}));
    v = combine(v, rotate(v, std::integral_constant<int, 0x128>{}));
#else
    #pragma unroll
    for (int n = 8; n; n /= 2) v = combine(v, __shfl_xor(v, n, 16));
#endif
    return v;
}

// Do not let a bad token or cache position become a raw out-of-bounds access.
__device__ __forceinline__ int64_t checked_index(int64_t idx, int64_t size, bool wrap) {
    if (wrap && idx < 0) idx += size;
    if (idx < 0 || idx >= size) {
        assert(false && "AutoCompile index out of range");
        __builtin_trap();
    }
    return idx;
}
