/*
 * warpgate_cuda.h -- WarpGate v7.1 GPU C ABI (extern "C", C99-compatible).
 *
 * All pointers prefixed d_ are device pointers. All work is enqueued on the caller's stream.
 *
 * Synchronisation contract:
 *   - warpgate_build_exp_lut, warpgate_encode_bf16_gpu, warpgate_decompress_bf16_gpu and
 *     warpgate_fused_dot_bf16_gpu are fully asynchronous (no host<->device sync).
 *   - warpgate_compress_bf16_gpu and warpgate_analyze_bf16_gpu perform exactly one stream sync:
 *     the readback of the uint32 outlier count needed to report the compressed size.
 *
 * Alignment: compressed buffers (d_out of encode, d_compressed of decode) must be 16-byte aligned.
 * Raw BF16 input/output buffers may have any 2-byte alignment; 16-byte aligned buffers take the
 * 128-bit vectorised path. Element counts need not be multiples of 8.
 */
#ifndef WARPGATE_CUDA_H
#define WARPGATE_CUDA_H

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#include "warpgate_format.h"

#if defined(_WIN32)
#  if defined(WARPGATE_BUILDING_DLL)
#    define WARPGATE_API __declspec(dllexport)
#  elif defined(WARPGATE_USING_DLL)
#    define WARPGATE_API __declspec(dllimport)
#  else
#    define WARPGATE_API
#  endif
#else
#  define WARPGATE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- sizing / introspection (host only, no CUDA calls) ---------------------------------- */

/* Worst-case compressed size for n elements (every element an outlier). */
WARPGATE_API size_t warpgate_compressed_bound(size_t num_elements);

/* Exact compressed size for n elements with a known outlier count. */
WARPGATE_API size_t warpgate_compressed_size(size_t num_elements, uint32_t outlier_count);

/* Bytes of device scratch needed by build/analyze/encode/compress (256-byte multiple). */
WARPGATE_API size_t warpgate_workspace_bytes(void);

WARPGATE_API warpgate_status_t warpgate_layout(uint64_t num_elements, uint32_t outlier_count,
                                               warpgate_layout_t* out_layout);

WARPGATE_API const char* warpgate_status_string(warpgate_status_t status);

/* cudaError_t (as int) recorded by the most recent WARPGATE_ERR_CUDA on this host thread. */
WARPGATE_API int warpgate_last_cuda_error(void);

WARPGATE_API const char* warpgate_version_string(void);

/* ---- dynamic exponent LUT ---------------------------------------------------------------- */

/* Shared-memory histogram of the 256 rotated exponent bytes + deterministic top-15 selection
 * (highest count first, ties -> lower exponent). Results stay in d_workspace for a following
 * encode; if d_lut256_out / d_top15_out are non-NULL they also receive copies
 * (lut256[e] = code 0..14 or 0x0F; top15_lut[code] = e, top15_lut[15] = 0). Async. */
WARPGATE_API warpgate_status_t warpgate_build_exp_lut(const void* d_in_bf16, size_t num_elements,
                                                      void* d_workspace,
                                                      uint8_t* d_lut256_out, uint8_t* d_top15_out,
                                                      cudaStream_t stream);

/* ---- one-shot compression ---------------------------------------------------------------- */

/* d_out must hold warpgate_compressed_bound(n) bytes. d_workspace may be NULL (then it is
 * allocated stream-ordered with cudaMallocAsync). Writes the exact blob size to
 * *out_compressed_bytes. One stream sync (outlier-count readback). */
WARPGATE_API warpgate_status_t warpgate_compress_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                          void* d_out, size_t out_capacity,
                                                          void* d_workspace,
                                                          size_t* out_compressed_bytes,
                                                          cudaStream_t stream);

/* ---- two-phase compression (exact-size output allocation) -------------------------------- */

/* build_exp_lut + readback of the outlier count (one stream sync). */
WARPGATE_API warpgate_status_t warpgate_analyze_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                         void* d_workspace, uint32_t* out_outlier_count,
                                                         cudaStream_t stream);

/* Fully async encode using the LUT/outlier count left in d_workspace by analyze/build_exp_lut on
 * the same stream. outlier_count is the value returned by analyze (used for the capacity check);
 * the input must not change between the two calls. */
WARPGATE_API warpgate_status_t warpgate_encode_bf16_gpu(const void* d_in_bf16, size_t num_elements,
                                                        void* d_workspace, uint32_t outlier_count,
                                                        void* d_out, size_t out_capacity,
                                                        cudaStream_t stream);

/* ---- decompression ------------------------------------------------------------------------ */

/* Bit-exact decode of a blob produced by any of the encoders above into num_elements BF16
 * values. Fully async; the outlier count is read on-device from the blob header. Outlier
 * reads are clamped to compressed_bytes, so a corrupt header cannot cause out-of-bounds access.
 * For untrusted input, validate the header on host first with warpgate_header_check(). */
WARPGATE_API warpgate_status_t warpgate_decompress_bf16_gpu(const void* d_compressed, size_t compressed_bytes,
                                                            void* d_out_bf16, size_t num_elements,
                                                            cudaStream_t stream);

/* ---- fused register-decode dot product ------------------------------------------------------ */

/* *d_result = sum_i bf16(w_i) * x_i, decoding w in registers (no decompression buffer).
 * Outliers are applied by a second small kernel. d_x: num_elements fp32 values. Async. */
WARPGATE_API warpgate_status_t warpgate_fused_dot_bf16_gpu(const void* d_compressed, size_t compressed_bytes,
                                                           size_t num_elements, const float* d_x,
                                                           float* d_result, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* WARPGATE_CUDA_H */
