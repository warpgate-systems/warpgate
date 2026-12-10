// warpgate_kernels.cu -- WarpGate v7.1 bit-exact BF16 GPU codec + extern "C" ABI.
//
// Pipeline (all on the caller's stream):
//   1. warpgate_hist_kernel        shared-memory (per-warp) 256-bin histogram of rotated exponents
//   2. warpgate_select_top15_kernel deterministic top-15 ranking -> lut256[256], top15_lut[16],
//                                  exact outlier count, reset of the slot allocator
//   3. warpgate_write_header_kernel blob header (magic, n, outlier count, top15) written on-device
//   4. warpgate_encode_kernel       128-bit loads, 4-bit codes + rotated mantissa bytes,
//                                  warp-aggregated outlier slot allocation (1 atomic per warp)
//   decode: warpgate_decode_kernel + warpgate_patch_outliers_kernel (count read on-device)
//
// Because the exact outlier count is known after step 2 and lives in device memory, the encoder
// writes the outlier sections directly at their final offsets: no compaction pass and no
// host sync until the caller wants the compressed size.

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "warpgate_cuda.h"
#include "warpgate_core.h"

namespace {

constexpr int kBlock = 256;
constexpr int kWarps = kBlock / 32;
constexpr unsigned kFullMask = 0xFFFFFFFFu;

thread_local cudaError_t g_last_cuda_error = cudaSuccess;

#define WG_CUDA_CHECK(call)                       \
    do {                                          \
        cudaError_t wg_err_ = (call);             \
        if (wg_err_ != cudaSuccess) {             \
            g_last_cuda_error = wg_err_;          \
            return WARPGATE_ERR_CUDA;             \
        }                                         \
    } while (0)

#define WG_LAUNCH_CHECK() WG_CUDA_CHECK(cudaGetLastError())

#define WG_STATUS_CHECK(expr)                     \
    do {                                          \
        warpgate_status_t wg_st_ = (expr);        \
        if (wg_st_ != WARPGATE_OK) return wg_st_; \
    } while (0)

// Device scratch shared by build_exp_lut / analyze / encode.
struct Workspace {
    uint32_t hist[256];
    uint32_t outlier_count;  // exact count from the histogram
    uint32_t slot_counter;   // outlier slots handed out by the encoder (== outlier_count after encode)
    uint32_t pad_[2];
    uint8_t lut256[256];     // exponent byte -> code 0..14, or 0x0F
    uint8_t top15[16];       // code -> exponent byte, [15] = 0
};
static_assert(sizeof(Workspace) == 1312, "unexpected Workspace size");
static_assert(offsetof(Workspace, slot_counter) == offsetof(Workspace, outlier_count) + 4,
              "outlier_count and slot_counter must be adjacent (single readback)");

constexpr size_t kWorkspaceBytes = (sizeof(Workspace) + 255) / 256 * 256;

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
inline bool aligned2(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 1u) == 0; }

warpgate_status_t sm_count(int* out) {
    int dev = 0;
    WG_CUDA_CHECK(cudaGetDevice(&dev));
    WG_CUDA_CHECK(cudaDeviceGetAttribute(out, cudaDevAttrMultiProcessorCount, dev));
    if (*out < 1) *out = 1;
    return WARPGATE_OK;
}

inline unsigned grid_for(uint64_t work_items, int max_blocks) {
    uint64_t b = (work_items + kBlock - 1) / kBlock;
    if (b < 1) b = 1;
    if (max_blocks > 0 && b > (uint64_t)max_blocks) b = (uint64_t)max_blocks;
    return (unsigned)b;
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

// Block-wide sum for kBlock threads; result valid in thread 0.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float s_part[kWarps];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kFullMask, v, off);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_part[warp] = v;
    __syncthreads();
    float r = 0.0f;
    if (warp == 0) {
        r = (lane < kWarps) ? s_part[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(kFullMask, r, off);
    }
    return r;
}

}  // namespace

// ============================================================================================
// Kernels
// ============================================================================================

// (1) Shared-memory exponent histogram with lane-private columns: s_hist[bin * 32 + lane].
// Weights concentrate on ~10 exponents, so a per-warp histogram makes all 32 lanes of an
// atomicAdd hit the same address and serialise. With one column per lane, the lanes of a warp
// always touch 32 different banks/addresses (conflict-free); only lanes with the same index in
// different warps share a counter, and those are separate instructions. 32 KB shared per block.
// Grid-stride; 128-bit loads when 16-B aligned.
__global__ void __launch_bounds__(kBlock)
warpgate_hist_kernel(const uint16_t* __restrict__ in, uint64_t n, int vec_ok,
                     uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[256 * 32];
    for (int i = threadIdx.x; i < 256 * 32; i += kBlock) s_hist[i] = 0u;
    __syncthreads();

    // my[e * 32] is this lane's counter for exponent e.
    uint32_t* my = s_hist + (threadIdx.x & 31u);
    const uint64_t stride = (uint64_t)gridDim.x * kBlock;
    const uint64_t t0 = (uint64_t)blockIdx.x * kBlock + threadIdx.x;
    uint64_t scalar_begin = 0;

    if (vec_ok) {
        const uint64_t nfull = n >> 3;
        const uint4* in4 = reinterpret_cast<const uint4*>(in);
        for (uint64_t v = t0; v < nfull; v += stride) {
            const uint4 q = in4[v];
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) atomicAdd(&my[(uint32_t)wg::rot_exp(wg::lane16(w4, i)) * 32u], 1u);
        }
        scalar_begin = nfull << 3;
    }
    for (uint64_t i = scalar_begin + t0; i < n; i += stride)
        atomicAdd(&my[(uint32_t)wg::rot_exp(in[i]) * 32u], 1u);
    __syncthreads();

    // Reduce the 32 lane columns of each bin; the rotated column index keeps the 32 threads of a
    // warp (32 consecutive bins) on 32 different banks.
    for (int b = threadIdx.x; b < 256; b += kBlock) {
        uint32_t s = 0;
#pragma unroll 8
        for (int j = 0; j < 32; ++j) s += s_hist[b * 32 + ((j + b) & 31)];
        if (s) atomicAdd(&g_hist[b], s);
    }
}

// (2) Top-15 selection: one block of 256 threads, one thread per exponent bin.
__global__ void __launch_bounds__(256)
warpgate_select_top15_kernel(Workspace* __restrict__ ws) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_red[8];
    const uint32_t t = threadIdx.x;
    const uint32_t c = ws->hist[t];
    s_cnt[t] = c;
    __syncthreads();

    const uint32_t rank = wg::exp_rank(s_cnt, t);
    uint32_t outl = 0;
    if (rank < 15u) {
        ws->top15[rank] = (uint8_t)t;
        ws->lut256[t] = (uint8_t)rank;
    } else {
        ws->lut256[t] = (uint8_t)wg::kSentinel;
        outl = c;
    }
    if (t == 0) ws->top15[15] = 0;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) outl += __shfl_down_sync(kFullMask, outl, off);
    if ((t & 31u) == 0) s_red[t >> 5] = outl;
    __syncthreads();
    if (t < 32) {
        uint32_t v = (t < 8) ? s_red[t] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(kFullMask, v, off);
        if (t == 0) {
            ws->outlier_count = v;
            ws->slot_counter = 0u;
        }
    }
}

// (3) Header written on-device from the workspace (no host round trip).
__global__ void warpgate_write_header_kernel(const Workspace* __restrict__ ws,
                                             warpgate_header_t* __restrict__ hdr, uint64_t n) {
    const uint32_t t = threadIdx.x;
    if (t < 16) hdr->top15_lut[t] = ws->top15[t];
    if (t < 24) hdr->reserved[t] = 0;
    if (t == 0) {
        hdr->magic = WARPGATE_MAGIC;
        hdr->version = (uint16_t)WARPGATE_FORMAT_VERSION;
        hdr->dtype = (uint16_t)WARPGATE_DTYPE_BF16;
        hdr->num_elements = n;
        hdr->outlier_count = ws->outlier_count;
        hdr->flags = 0u;
    }
}

// (4) Bit-exact encoder: one thread per 8 elements.
template <bool kVecIn>
__global__ void __launch_bounds__(kBlock)
warpgate_encode_kernel(const uint16_t* __restrict__ in, uint64_t n, uint64_t num_vec8,
                       Workspace* __restrict__ ws, uint32_t* __restrict__ out_nibbles,
                       uint2* __restrict__ out_mant, uint32_t* __restrict__ out_outlier_idx) {
    __shared__ uint8_t s_lut[256];
    for (int i = threadIdx.x; i < 256; i += kBlock) s_lut[i] = ws->lut256[i];
    __syncthreads();

    const uint64_t v = (uint64_t)blockIdx.x * kBlock + threadIdx.x;
    const bool active = v < num_vec8;  // no early return: the whole warp joins the shuffles below

    uint32_t words[4] = {0u, 0u, 0u, 0u};
    uint32_t valid = 0;
    if (active) {
        const uint64_t base = v * 8u;
        const uint64_t rem = n - base;
        valid = rem >= 8u ? 8u : (uint32_t)rem;
        if (kVecIn && valid == 8u) {
            const uint4 q = reinterpret_cast<const uint4*>(in)[v];
            words[0] = q.x; words[1] = q.y; words[2] = q.z; words[3] = q.w;
        } else {
            for (uint32_t i = 0; i < valid; ++i)
                words[i >> 1] |= (uint32_t)in[base + i] << ((i & 1u) * 16u);
        }
    }

    uint32_t nib = 0, mlo = 0, mhi = 0, omask = 0;
    wg::encode_vec8(words, valid, s_lut, &nib, &mlo, &mhi, &omask);

    // Warp-aggregated outlier slot allocation: inclusive scan of per-lane counts,
    // one atomicAdd per warp, slots contiguous and ordered by lane within the warp.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cnt = (uint32_t)__popc(omask);
    uint32_t incl = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t y = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= (uint32_t)off) incl += y;
    }
    const uint32_t warp_total = __shfl_sync(kFullMask, incl, 31);
    uint32_t warp_base = 0;
    if (lane == 31u && warp_total != 0u) warp_base = atomicAdd(&ws->slot_counter, warp_total);
    warp_base = __shfl_sync(kFullMask, warp_base, 31);

    if (active) {
        out_nibbles[v] = nib;
        out_mant[v] = make_uint2(mlo, mhi);
        if (omask) {
            const uint32_t total = ws->outlier_count;
            uint8_t* out_exps = reinterpret_cast<uint8_t*>(out_outlier_idx + total);
            uint32_t slot = warp_base + incl - cnt;
            while (omask) {
                const int i = __ffs(omask) - 1;
                omask &= omask - 1u;
                if (slot < total) {  // only false if the input changed after analysis
                    out_outlier_idx[slot] = (uint32_t)(v * 8u + (uint64_t)i);
                    out_exps[slot] = wg::rot_exp(wg::lane16(words, i));
                }
                ++slot;
            }
        }
    }
}

// Decoder: one thread per 8 elements; outlier lanes are patched afterwards.
template <bool kVecOut>
__global__ void __launch_bounds__(kBlock)
warpgate_decode_kernel(const warpgate_header_t* __restrict__ hdr,
                       const uint32_t* __restrict__ in_nibbles, const uint2* __restrict__ in_mant,
                       uint16_t* __restrict__ out, uint64_t n, uint64_t num_vec8) {
    __shared__ uint8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = hdr->top15_lut[threadIdx.x];
    __syncthreads();

    const uint64_t v = (uint64_t)blockIdx.x * kBlock + threadIdx.x;
    if (v >= num_vec8) return;

    const uint2 m = in_mant[v];
    uint32_t words[4];
    wg::decode_vec8(in_nibbles[v], m.x, m.y, s_lut, words);

    const uint64_t base = v * 8u;
    const uint64_t rem = n - base;
    if (kVecOut && rem >= 8u) {
        reinterpret_cast<uint4*>(out)[v] = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        const uint32_t valid = rem >= 8u ? 8u : (uint32_t)rem;
        for (uint32_t i = 0; i < valid; ++i) out[base + i] = wg::lane16(words, (int)i);
    }
}

// Outlier fix-up: grid-stride over the outlier list; count read on-device, clamped to the
// number of records that physically fit in the compressed buffer.
__global__ void __launch_bounds__(kBlock)
warpgate_patch_outliers_kernel(const warpgate_header_t* __restrict__ hdr,
                               const uint8_t* __restrict__ mant_bytes,
                               const uint32_t* __restrict__ outlier_idx, uint32_t max_outliers,
                               uint16_t* __restrict__ out, uint64_t n) {
    uint32_t count = hdr->outlier_count;
    if (count > max_outliers) count = max_outliers;
    const uint8_t* exps = reinterpret_cast<const uint8_t*>(outlier_idx + count);
    const uint32_t stride = gridDim.x * kBlock;
    for (uint32_t k = blockIdx.x * kBlock + threadIdx.x; k < count; k += stride) {
        const uint32_t j = outlier_idx[k];
        if ((uint64_t)j < n) out[j] = wg::unrotate(exps[k], mant_bytes[j]);
    }
}

// Fused register-level decode + dot product (no global decompression buffer).
// Outlier lanes contribute 0 here and are added exactly by warpgate_dot_outliers_kernel.
template <bool kVecX>
__global__ void __launch_bounds__(kBlock)
warpgate_fused_dot_kernel(const warpgate_header_t* __restrict__ hdr,
                          const uint32_t* __restrict__ in_nibbles, const uint2* __restrict__ in_mant,
                          const float* __restrict__ x, float* __restrict__ result, uint64_t n,
                          uint64_t num_vec8) {
    __shared__ uint8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = hdr->top15_lut[threadIdx.x];
    __syncthreads();

    const uint64_t v = (uint64_t)blockIdx.x * kBlock + threadIdx.x;
    float acc = 0.0f;
    if (v < num_vec8) {
        const uint32_t nib = in_nibbles[v];
        const uint2 m = in_mant[v];
        uint32_t words[4];
        wg::decode_vec8(nib, m.x, m.y, s_lut, words);

        const uint64_t base = v * 8u;
        const uint64_t rem = n - base;
        float xv[8];
        if (kVecX && rem >= 8u) {
            const float4 x0 = reinterpret_cast<const float4*>(x)[v * 2u];
            const float4 x1 = reinterpret_cast<const float4*>(x)[v * 2u + 1u];
            xv[0] = x0.x; xv[1] = x0.y; xv[2] = x0.z; xv[3] = x0.w;
            xv[4] = x1.x; xv[5] = x1.y; xv[6] = x1.z; xv[7] = x1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = ((uint64_t)i < rem) ? x[base + i] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool outlier = ((nib >> (4 * i)) & 0x0Fu) == wg::kSentinel;
            if ((uint64_t)i < rem && !outlier)
                acc = fmaf(bf16_bits_to_float(wg::lane16(words, i)), xv[i], acc);
        }
    }
    const float total = block_sum(acc);
    if (threadIdx.x == 0 && total != 0.0f) atomicAdd(result, total);
}

__global__ void __launch_bounds__(kBlock)
warpgate_dot_outliers_kernel(const warpgate_header_t* __restrict__ hdr,
                             const uint8_t* __restrict__ mant_bytes,
                             const uint32_t* __restrict__ outlier_idx, uint32_t max_outliers,
                             const float* __restrict__ x, float* __restrict__ result, uint64_t n) {
    uint32_t count = hdr->outlier_count;
    if (count > max_outliers) count = max_outliers;
    const uint8_t* exps = reinterpret_cast<const uint8_t*>(outlier_idx + count);
    float acc = 0.0f;
    const uint32_t stride = gridDim.x * kBlock;
    for (uint32_t k = blockIdx.x * kBlock + threadIdx.x; k < count; k += stride) {
        const uint32_t j = outlier_idx[k];
        if ((uint64_t)j < n)
            acc = fmaf(bf16_bits_to_float(wg::unrotate(exps[k], mant_bytes[j])), x[j], acc);
    }
    const float total = block_sum(acc);
    if (threadIdx.x == 0 && total != 0.0f) atomicAdd(result, total);
}

// ============================================================================================
// Host helpers
// ============================================================================================

namespace {

warpgate_status_t check_input(const void* d_in, size_t n) {
    if ((uint64_t)n > WARPGATE_MAX_ELEMENTS) return WARPGATE_ERR_TOO_LARGE;
    if (n > 0 && d_in == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (n > 0 && !aligned2(d_in)) return WARPGATE_ERR_MISALIGNED;
    return WARPGATE_OK;
}

warpgate_status_t launch_build_lut(const void* d_in, uint64_t n, Workspace* ws, cudaStream_t stream) {
    WG_CUDA_CHECK(cudaMemsetAsync(ws->hist, 0, sizeof(ws->hist), stream));
    if (n > 0) {
        int sms = 1;
        WG_STATUS_CHECK(sm_count(&sms));
        const int vec_ok = aligned16(d_in) ? 1 : 0;
        const uint64_t work = vec_ok ? (n + 7u) / 8u : n;
        warpgate_hist_kernel<<<grid_for(work, sms * 8), kBlock, 0, stream>>>(
            static_cast<const uint16_t*>(d_in), n, vec_ok, ws->hist);
        WG_LAUNCH_CHECK();
    }
    warpgate_select_top15_kernel<<<1, 256, 0, stream>>>(ws);
    WG_LAUNCH_CHECK();
    return WARPGATE_OK;
}

warpgate_status_t launch_encode(const void* d_in, uint64_t n, Workspace* ws, uint8_t* d_out,
                                const warpgate_layout_t& L, cudaStream_t stream) {
    warpgate_write_header_kernel<<<1, 32, 0, stream>>>(ws, reinterpret_cast<warpgate_header_t*>(d_out), n);
    WG_LAUNCH_CHECK();
    if (L.num_vec8 == 0) return WARPGATE_OK;
    const unsigned grid = grid_for(L.num_vec8, 0);
    const uint16_t* in = static_cast<const uint16_t*>(d_in);
    uint32_t* nib = reinterpret_cast<uint32_t*>(d_out + L.nibble_offset);
    uint2* mant = reinterpret_cast<uint2*>(d_out + L.mantissa_offset);
    uint32_t* oidx = reinterpret_cast<uint32_t*>(d_out + L.outlier_index_offset);
    if (aligned16(d_in)) {
        warpgate_encode_kernel<true><<<grid, kBlock, 0, stream>>>(in, n, L.num_vec8, ws, nib, mant, oidx);
    } else {
        warpgate_encode_kernel<false><<<grid, kBlock, 0, stream>>>(in, n, L.num_vec8, ws, nib, mant, oidx);
    }
    WG_LAUNCH_CHECK();
    return WARPGATE_OK;
}

// Shared prologue for decode-side entry points.
warpgate_status_t decode_setup(const void* d_compressed, size_t compressed_bytes, size_t n,
                               warpgate_layout_t* L, uint32_t* max_outliers) {
    if (d_compressed == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (!aligned16(d_compressed)) return WARPGATE_ERR_MISALIGNED;
    WG_STATUS_CHECK(warpgate_layout_compute((uint64_t)n, 0, L));
    if ((uint64_t)compressed_bytes < L->outlier_index_offset) return WARPGATE_ERR_BUFFER_TOO_SMALL;
    uint64_t cap = ((uint64_t)compressed_bytes - L->outlier_index_offset) / 5u;
    if (cap > n) cap = n;
    *max_outliers = (uint32_t)cap;
    return WARPGATE_OK;
}

}  // namespace

// ============================================================================================
// extern "C" ABI
// ============================================================================================

extern "C" {

WARPGATE_API size_t warpgate_compressed_bound(size_t num_elements) {
    warpgate_layout_t L;
    if (warpgate_layout_compute((uint64_t)num_elements, (uint64_t)num_elements, &L) != WARPGATE_OK) return 0;
    return (size_t)L.total_bytes;
}

WARPGATE_API size_t warpgate_compressed_size(size_t num_elements, uint32_t outlier_count) {
    warpgate_layout_t L;
    if (warpgate_layout_compute((uint64_t)num_elements, outlier_count, &L) != WARPGATE_OK) return 0;
    return (size_t)L.total_bytes;
}

WARPGATE_API size_t warpgate_workspace_bytes(void) { return kWorkspaceBytes; }

WARPGATE_API warpgate_status_t warpgate_layout(uint64_t num_elements, uint32_t outlier_count,
                                               warpgate_layout_t* out_layout) {
    return warpgate_layout_compute(num_elements, outlier_count, out_layout);
}

WARPGATE_API const char* warpgate_status_string(warpgate_status_t status) {
    switch (status) {
        case WARPGATE_OK: return "ok";
        case WARPGATE_ERR_INVALID_ARGUMENT: return "invalid argument";
        case WARPGATE_ERR_MISALIGNED: return "misaligned pointer (compressed buffers need 16-byte alignment, BF16 buffers 2-byte)";
        case WARPGATE_ERR_TOO_LARGE: return "tensor too large (max 2^32-1 elements)";
        case WARPGATE_ERR_BUFFER_TOO_SMALL: return "buffer too small";
        case WARPGATE_ERR_CORRUPT: return "corrupt or inconsistent data";
        case WARPGATE_ERR_CUDA: return "CUDA error (see warpgate_last_cuda_error)";
    }
    return "unknown status";
}

WARPGATE_API int warpgate_last_cuda_error(void) { return (int)g_last_cuda_error; }

WARPGATE_API const char* warpgate_version_string(void) { return "WarpGate 7.1.0 (format 0x0701)"; }

WARPGATE_API warpgate_status_t warpgate_build_exp_lut(const void* d_in_bf16, size_t num_elements,
                                                      void* d_workspace, uint8_t* d_lut256_out,
                                                      uint8_t* d_top15_out, cudaStream_t stream) {
    WG_STATUS_CHECK(check_input(d_in_bf16, num_elements));
    if (d_workspace == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    Workspace* ws = static_cast<Workspace*>(d_workspace);
    WG_STATUS_CHECK(launch_build_lut(d_in_bf16, (uint64_t)num_elements, ws, stream));
    if (d_lut256_out)
        WG_CUDA_CHECK(cudaMemcpyAsync(d_lut256_out, ws->lut256, 256, cudaMemcpyDeviceToDevice, stream));
    if (d_top15_out)
        WG_CUDA_CHECK(cudaMemcpyAsync(d_top15_out, ws->top15, 16, cudaMemcpyDeviceToDevice, stream));
    return WARPGATE_OK;
}

WARPGATE_API warpgate_status_t warpgate_analyze_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                         void* d_workspace, uint32_t* out_outlier_count,
                                                         cudaStream_t stream) {
    if (out_outlier_count == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    WG_STATUS_CHECK(warpgate_build_exp_lut(d_in_bf16, num_elements, d_workspace, nullptr, nullptr, stream));
    Workspace* ws = static_cast<Workspace*>(d_workspace);
    uint32_t count = 0;
    WG_CUDA_CHECK(cudaMemcpyAsync(&count, &ws->outlier_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    WG_CUDA_CHECK(cudaStreamSynchronize(stream));
    *out_outlier_count = count;
    return WARPGATE_OK;
}

WARPGATE_API warpgate_status_t warpgate_encode_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                        void* d_workspace, uint32_t outlier_count,
                                                        void* d_out, size_t out_capacity,
                                                        cudaStream_t stream) {
    WG_STATUS_CHECK(check_input(d_in_bf16, num_elements));
    if (d_workspace == nullptr || d_out == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (!aligned16(d_out)) return WARPGATE_ERR_MISALIGNED;
    warpgate_layout_t L;
    WG_STATUS_CHECK(warpgate_layout_compute((uint64_t)num_elements, outlier_count, &L));
    if (L.total_bytes > (uint64_t)out_capacity) return WARPGATE_ERR_BUFFER_TOO_SMALL;
    return launch_encode(d_in_bf16, (uint64_t)num_elements, static_cast<Workspace*>(d_workspace),
                         static_cast<uint8_t*>(d_out), L, stream);
}

WARPGATE_API warpgate_status_t warpgate_compress_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                          void* d_out, size_t out_capacity,
                                                          void* d_workspace, size_t* out_compressed_bytes,
                                                          cudaStream_t stream) {
    WG_STATUS_CHECK(check_input(d_in_bf16, num_elements));
    if (d_out == nullptr || out_compressed_bytes == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (!aligned16(d_out)) return WARPGATE_ERR_MISALIGNED;
    if ((uint64_t)out_capacity < (uint64_t)warpgate_compressed_bound(num_elements))
        return WARPGATE_ERR_BUFFER_TOO_SMALL;

    // Layout of the fixed sections does not depend on the outlier count; the encoder places the
    // exponent section using the on-device count.
    warpgate_layout_t L;
    WG_STATUS_CHECK(warpgate_layout_compute((uint64_t)num_elements, 0, &L));

    bool owns_ws = false;
    Workspace* ws = static_cast<Workspace*>(d_workspace);
    if (ws == nullptr) {
        void* p = nullptr;
        WG_CUDA_CHECK(cudaMallocAsync(&p, kWorkspaceBytes, stream));
        ws = static_cast<Workspace*>(p);
        owns_ws = true;
    }

    warpgate_status_t st = launch_build_lut(d_in_bf16, (uint64_t)num_elements, ws, stream);
    if (st == WARPGATE_OK)
        st = launch_encode(d_in_bf16, (uint64_t)num_elements, ws, static_cast<uint8_t*>(d_out), L, stream);

    // The single host<->device sync: read back {outlier_count, slot_counter}.
    uint32_t counts[2] = {0u, 0u};
    if (st == WARPGATE_OK) {
        cudaError_t e = cudaMemcpyAsync(counts, &ws->outlier_count, sizeof(counts), cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) { g_last_cuda_error = e; st = WARPGATE_ERR_CUDA; }
    }
    if (owns_ws) {
        cudaError_t e = cudaFreeAsync(ws, stream);
        if (e != cudaSuccess && st == WARPGATE_OK) { g_last_cuda_error = e; st = WARPGATE_ERR_CUDA; }
    }
    if (st == WARPGATE_OK) {
        cudaError_t e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) { g_last_cuda_error = e; st = WARPGATE_ERR_CUDA; }
    }
    if (st != WARPGATE_OK) return st;

    // Every outlier found by the histogram must have received exactly one slot.
    if (counts[0] != counts[1] || (uint64_t)counts[0] > (uint64_t)num_elements) return WARPGATE_ERR_CORRUPT;
    *out_compressed_bytes = warpgate_compressed_size(num_elements, counts[0]);
    return WARPGATE_OK;
}

WARPGATE_API warpgate_status_t warpgate_decompress_bf16_gpu(const void* d_compressed, size_t compressed_bytes,
                                                            void* d_out_bf16, size_t num_elements,
                                                            cudaStream_t stream) {
    if (num_elements > 0 && d_out_bf16 == nullptr) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (num_elements > 0 && !aligned2(d_out_bf16)) return WARPGATE_ERR_MISALIGNED;
    warpgate_layout_t L;
    uint32_t max_outliers = 0;
    WG_STATUS_CHECK(decode_setup(d_compressed, compressed_bytes, num_elements, &L, &max_outliers));
    if (L.num_vec8 == 0) return WARPGATE_OK;

    const uint8_t* base = static_cast<const uint8_t*>(d_compressed);
    const warpgate_header_t* hdr = reinterpret_cast<const warpgate_header_t*>(base);
    const uint32_t* nib = reinterpret_cast<const uint32_t*>(base + L.nibble_offset);
    const uint2* mant = reinterpret_cast<const uint2*>(base + L.mantissa_offset);
    const uint32_t* oidx = reinterpret_cast<const uint32_t*>(base + L.outlier_index_offset);
    uint16_t* out = static_cast<uint16_t*>(d_out_bf16);

    const unsigned grid = grid_for(L.num_vec8, 0);
    if (aligned16(d_out_bf16)) {
        warpgate_decode_kernel<true><<<grid, kBlock, 0, stream>>>(hdr, nib, mant, out, L.num_elements, L.num_vec8);
    } else {
        warpgate_decode_kernel<false><<<grid, kBlock, 0, stream>>>(hdr, nib, mant, out, L.num_elements, L.num_vec8);
    }
    WG_LAUNCH_CHECK();

    if (max_outliers > 0) {
        int sms = 1;
        WG_STATUS_CHECK(sm_count(&sms));
        warpgate_patch_outliers_kernel<<<grid_for(max_outliers, sms * 4), kBlock, 0, stream>>>(
            hdr, base + L.mantissa_offset, oidx, max_outliers, out, L.num_elements);
        WG_LAUNCH_CHECK();
    }
    return WARPGATE_OK;
}

WARPGATE_API warpgate_status_t warpgate_fused_dot_bf16_gpu(const void* d_compressed, size_t compressed_bytes,
                                                           size_t num_elements, const float* d_x,
                                                           float* d_result, cudaStream_t stream) {
    if (d_result == nullptr || (num_elements > 0 && d_x == nullptr)) return WARPGATE_ERR_INVALID_ARGUMENT;
    if ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0) return WARPGATE_ERR_MISALIGNED;
    warpgate_layout_t L;
    uint32_t max_outliers = 0;
    WG_STATUS_CHECK(decode_setup(d_compressed, compressed_bytes, num_elements, &L, &max_outliers));
    WG_CUDA_CHECK(cudaMemsetAsync(d_result, 0, sizeof(float), stream));
    if (L.num_vec8 == 0) return WARPGATE_OK;

    const uint8_t* base = static_cast<const uint8_t*>(d_compressed);
    const warpgate_header_t* hdr = reinterpret_cast<const warpgate_header_t*>(base);
    const uint32_t* nib = reinterpret_cast<const uint32_t*>(base + L.nibble_offset);
    const uint2* mant = reinterpret_cast<const uint2*>(base + L.mantissa_offset);
    const uint32_t* oidx = reinterpret_cast<const uint32_t*>(base + L.outlier_index_offset);

    const unsigned grid = grid_for(L.num_vec8, 0);
    if (aligned16(d_x)) {
        warpgate_fused_dot_kernel<true><<<grid, kBlock, 0, stream>>>(hdr, nib, mant, d_x, d_result, L.num_elements, L.num_vec8);
    } else {
        warpgate_fused_dot_kernel<false><<<grid, kBlock, 0, stream>>>(hdr, nib, mant, d_x, d_result, L.num_elements, L.num_vec8);
    }
    WG_LAUNCH_CHECK();

    if (max_outliers > 0) {
        int sms = 1;
        WG_STATUS_CHECK(sm_count(&sms));
        warpgate_dot_outliers_kernel<<<grid_for(max_outliers, sms * 4), kBlock, 0, stream>>>(
            hdr, base + L.mantissa_offset, oidx, max_outliers, d_x, d_result, L.num_elements);
        WG_LAUNCH_CHECK();
    }
    return WARPGATE_OK;
}

}  // extern "C"
