/*
 * warpgate_format.h -- WarpGate v7.1 compressed-blob format (pure C99, no CUDA dependency).
 *
 * Every compressed BF16 tensor is one self-describing, little-endian blob:
 *
 *   offset 0                : warpgate_header_t (64 bytes)
 *   nibble_offset   (=64)   : uint32 per 8 elements, 4-bit code per element (element i -> bits 4i..4i+3)
 *                             codes 0..14 index top15_lut, 0x0F = outlier sentinel
 *   mantissa_offset (16-al) : 1 byte per element (padded to a multiple of 8 elements):
 *                             low byte of rotl16(bf16, 1) == (mantissa7 << 1) | sign
 *   outlier_index_offset    : uint32[outlier_count]  element indices whose exponent is not in the top 15
 *   outlier_exp_offset      : uint8 [outlier_count]  raw 8-bit exponents for those elements
 *
 * Section starts are 16-byte aligned (relative to the blob start), so a blob that starts on a
 * 16-byte boundary can be read with vectorised loads.  Padding lanes (elements >= n inside the
 * last group of 8) are encoded as code 0 / mantissa 0 and are never written on decode.
 */
#ifndef WARPGATE_FORMAT_H
#define WARPGATE_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WARPGATE_MAGIC            0x31544757u /* "WGT1" as little-endian bytes */
#define WARPGATE_FORMAT_VERSION   0x0701u     /* v7.1 */
#define WARPGATE_DTYPE_BF16       1u
#define WARPGATE_HEADER_BYTES     64u
#define WARPGATE_SECTION_ALIGN    16u
#define WARPGATE_NIBBLE_SENTINEL  0x0Fu
#define WARPGATE_MAX_ELEMENTS     0xFFFFFFFFull /* outlier indices are uint32 */

typedef enum warpgate_status {
    WARPGATE_OK                   = 0,
    WARPGATE_ERR_INVALID_ARGUMENT = 1,
    WARPGATE_ERR_MISALIGNED       = 2,
    WARPGATE_ERR_TOO_LARGE        = 3,
    WARPGATE_ERR_BUFFER_TOO_SMALL = 4,
    WARPGATE_ERR_CORRUPT          = 5,
    WARPGATE_ERR_CUDA             = 6
} warpgate_status_t;

typedef struct warpgate_header {
    uint32_t magic;          /* WARPGATE_MAGIC */
    uint16_t version;        /* WARPGATE_FORMAT_VERSION */
    uint16_t dtype;          /* WARPGATE_DTYPE_BF16 */
    uint64_t num_elements;   /* logical element count n */
    uint32_t outlier_count;  /* number of entries in the outlier sections */
    uint32_t flags;          /* reserved, 0 */
    uint8_t  top15_lut[16];  /* code -> rotated exponent byte; [15] is a placeholder (0) */
    uint8_t  reserved[24];   /* 0 */
} warpgate_header_t;

#ifdef __cplusplus
static_assert(sizeof(warpgate_header_t) == WARPGATE_HEADER_BYTES, "warpgate_header_t must be 64 bytes");
#else
typedef char warpgate_header_size_check_[(sizeof(warpgate_header_t) == WARPGATE_HEADER_BYTES) ? 1 : -1];
#endif

typedef struct warpgate_layout {
    uint64_t num_elements;
    uint64_t num_vec8;             /* ceil(n / 8) */
    uint64_t outlier_count;
    uint64_t nibble_offset;
    uint64_t nibble_bytes;         /* 4 * num_vec8 */
    uint64_t mantissa_offset;
    uint64_t mantissa_bytes;       /* 8 * num_vec8 */
    uint64_t outlier_index_offset;
    uint64_t outlier_exp_offset;   /* outlier_index_offset + 4 * outlier_count */
    uint64_t total_bytes;          /* outlier_exp_offset + outlier_count */
} warpgate_layout_t;

static inline uint64_t warpgate_round_up_u64(uint64_t x, uint64_t a) {
    return (x + a - 1u) / a * a;
}

/* Byte layout of a blob holding n elements with the given outlier count. Header-only, no CUDA. */
static inline warpgate_status_t warpgate_layout_compute(uint64_t n, uint64_t outlier_count,
                                                        warpgate_layout_t* L) {
    if (L == NULL) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (n > WARPGATE_MAX_ELEMENTS) return WARPGATE_ERR_TOO_LARGE;
    if (outlier_count > n) return WARPGATE_ERR_INVALID_ARGUMENT;
    L->num_elements         = n;
    L->num_vec8             = (n + 7u) / 8u;
    L->outlier_count        = outlier_count;
    L->nibble_offset        = WARPGATE_HEADER_BYTES;
    L->nibble_bytes         = 4u * L->num_vec8;
    L->mantissa_offset      = L->nibble_offset + warpgate_round_up_u64(L->nibble_bytes, WARPGATE_SECTION_ALIGN);
    L->mantissa_bytes       = 8u * L->num_vec8;
    L->outlier_index_offset = L->mantissa_offset + warpgate_round_up_u64(L->mantissa_bytes, WARPGATE_SECTION_ALIGN);
    L->outlier_exp_offset   = L->outlier_index_offset + 4u * outlier_count;
    L->total_bytes          = L->outlier_exp_offset + outlier_count;
    return WARPGATE_OK;
}

/* Host-side validation of a header copied to host memory.
 * expected_n == UINT64_MAX accepts any element count. */
static inline warpgate_status_t warpgate_header_check(const warpgate_header_t* h, uint64_t expected_n,
                                                      uint64_t compressed_bytes) {
    warpgate_layout_t L;
    if (h == NULL) return WARPGATE_ERR_INVALID_ARGUMENT;
    if (compressed_bytes < WARPGATE_HEADER_BYTES) return WARPGATE_ERR_BUFFER_TOO_SMALL;
    if (h->magic != WARPGATE_MAGIC || h->version != WARPGATE_FORMAT_VERSION ||
        h->dtype != WARPGATE_DTYPE_BF16) return WARPGATE_ERR_CORRUPT;
    if (expected_n != UINT64_MAX && h->num_elements != expected_n) return WARPGATE_ERR_CORRUPT;
    if (warpgate_layout_compute(h->num_elements, h->outlier_count, &L) != WARPGATE_OK) return WARPGATE_ERR_CORRUPT;
    if (L.total_bytes > compressed_bytes) return WARPGATE_ERR_BUFFER_TOO_SMALL;
    return WARPGATE_OK;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* WARPGATE_FORMAT_H */
