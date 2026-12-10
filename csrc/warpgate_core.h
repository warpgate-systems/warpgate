// warpgate_core.h -- bit-level primitives shared by the CUDA kernels and the CPU test harness.
// Everything here is __host__ __device__ so the exact same code is verified on CPU and run on GPU.
#pragma once

#include <stdint.h>

#if defined(__CUDACC__) || defined(__CUDA__)
#define WG_HD __host__ __device__ __forceinline__
#else
#define WG_HD inline
#endif

namespace wg {

constexpr uint32_t kSentinel = 0x0Fu;

// BF16 bits -> 8-bit IEEE exponent == high byte of rotl16(w, 1).
WG_HD uint8_t rot_exp(uint16_t w) { return (uint8_t)((w >> 7) & 0xFFu); }

// BF16 bits -> low byte of rotl16(w, 1) == (7-bit mantissa << 1) | sign.
WG_HD uint8_t rot_mant(uint16_t w) { return (uint8_t)(((w & 0x7Fu) << 1) | (w >> 15)); }

// Inverse of the rotation: (exponent byte, mantissa byte) -> BF16 bits.
WG_HD uint16_t unrotate(uint8_t e, uint8_t m) {
    const uint16_t r = (uint16_t)(((uint16_t)e << 8) | (uint16_t)m);
    return (uint16_t)((r >> 1) | ((r & 1u) << 15));
}

// Lane i (0..7) of 8 BF16 values packed little-endian in 4 words.
WG_HD uint16_t lane16(const uint32_t words[4], int i) {
    return (uint16_t)(words[i >> 1] >> ((i & 1) * 16));
}

// Rank of exponent t among 256 histogram bins: number of bins that sort before it
// (higher count first, ties broken by lower exponent). Ranks form a permutation of 0..255.
WG_HD uint32_t exp_rank(const uint32_t* counts, uint32_t t) {
    const uint32_t c = counts[t];
    uint32_t rank = 0;
    for (uint32_t j = 0; j < 256u; ++j) {
        const uint32_t cj = counts[j];
        rank += (cj > c) || (cj == c && j < t);
    }
    return rank;
}

// Encode one group of 8 lanes. valid = number of real elements (0..8); padding lanes get
// code 0 / mantissa 0. Bit i of *outlier_mask is set for each real lane whose code is 0x0F.
WG_HD void encode_vec8(const uint32_t words[4], uint32_t valid, const uint8_t* lut256,
                       uint32_t* nibbles, uint32_t* mant_lo, uint32_t* mant_hi,
                       uint32_t* outlier_mask) {
    uint32_t nib = 0, lo = 0, hi = 0, om = 0;
#if defined(__CUDACC__) || defined(__CUDA__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) {
        uint32_t code = 0, m = 0;
        if ((uint32_t)i < valid) {
            const uint16_t w = lane16(words, i);
            code = lut256[rot_exp(w)] & 0x0Fu;
            m = rot_mant(w);
            if (code == kSentinel) om |= (1u << i);
        }
        nib |= code << (4 * i);
        if (i < 4) lo |= m << (8 * i);
        else       hi |= m << (8 * (i - 4));
    }
    *nibbles = nib;
    *mant_lo = lo;
    *mant_hi = hi;
    *outlier_mask = om;
}

// Decode one group of 8 lanes (outlier lanes get top15[15] as a placeholder exponent and are
// fixed up afterwards from the outlier sections).
WG_HD void decode_vec8(uint32_t nibbles, uint32_t mant_lo, uint32_t mant_hi, const uint8_t* top15,
                       uint32_t words[4]) {
#if defined(__CUDACC__) || defined(__CUDA__)
#pragma unroll
#endif
    for (int k = 0; k < 4; ++k) {
        const uint32_t mw = (k < 2) ? mant_lo : mant_hi;
        const int i0 = 2 * k, i1 = 2 * k + 1;
        const uint8_t e0 = top15[(nibbles >> (4 * i0)) & 0x0Fu];
        const uint8_t e1 = top15[(nibbles >> (4 * i1)) & 0x0Fu];
        const uint8_t m0 = (uint8_t)(mw >> ((k & 1) * 16));
        const uint8_t m1 = (uint8_t)(mw >> ((k & 1) * 16 + 8));
        words[k] = (uint32_t)unrotate(e0, m0) | ((uint32_t)unrotate(e1, m1) << 16);
    }
}

}  // namespace wg
