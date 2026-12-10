// capi_roundtrip.cu -- standalone C-ABI round-trip test + benchmark for libwarpgate.so.
// Synthetic BF16 "weights" (Gaussian, std 0.02, plus inf/nan/denormal/-0 edge cases), every
// element count class (multiples of 8 and odd tails), aligned and misaligned input pointers.
//   make example && ./build/warpgate_capi_example [num_elements]

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "warpgate_cuda.h"

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err_ = (call);                                                         \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA Error at %s:%d -> %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err_));                                             \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

#define WG_CHECK(call)                                                                     \
    do {                                                                                   \
        warpgate_status_t st_ = (call);                                                    \
        if (st_ != WARPGATE_OK) {                                                          \
            fprintf(stderr, "WarpGate Error at %s:%d -> %s (cuda: %s)\n", __FILE__, __LINE__, \
                    warpgate_status_string(st_),                                           \
                    cudaGetErrorString((cudaError_t)warpgate_last_cuda_error()));          \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t xorshift32() {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float uniform01() { return ((xorshift32() >> 8) + 0.5f) * (1.0f / 16777216.0f); }

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);  // quiet NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void make_weights(std::vector<uint16_t>& w) {
    for (size_t i = 0; i < w.size(); i += 2) {
        const float u1 = uniform01(), u2 = uniform01();
        const float r = sqrtf(-2.0f * logf(u1)) * 0.02f;
        w[i] = f32_to_bf16_rne(r * cosf(6.28318530718f * u2));
        if (i + 1 < w.size()) w[i + 1] = f32_to_bf16_rne(r * sinf(6.28318530718f * u2));
    }
    const uint16_t specials[] = {0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0000, 0x8000, 0x0001, 0x807F,
                                 0x7F7F, 0xFF7F, 0x3F80, 0x4700};
    for (size_t k = 0; k < sizeof(specials) / sizeof(specials[0]) && k < w.size(); ++k)
        w[(size_t)xorshift32() % w.size()] = specials[k];
}

static int roundtrip(const uint16_t* d_src, size_t n, const std::vector<uint16_t>& expect,
                     cudaStream_t stream, bool verbose) {
    const size_t bound = warpgate_compressed_bound(n);
    uint8_t* d_blob = nullptr;
    uint16_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_blob, bound ? bound : 1));
    CUDA_CHECK(cudaMalloc(&d_out, (n + 1) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemsetAsync(d_out, 0xAB, (n + 1) * sizeof(uint16_t), stream));

    size_t comp = 0;
    WG_CHECK(warpgate_compress_bf16_gpu(d_src, n, d_blob, bound, nullptr, &comp, stream));
    WG_CHECK(warpgate_decompress_bf16_gpu(d_blob, comp, d_out, n, stream));

    std::vector<uint16_t> got(n + 1);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, (n + 1) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int ok = memcmp(got.data(), expect.data(), n * sizeof(uint16_t)) == 0 && got[n] == 0xABAB;
    if (verbose || !ok)
        printf("  n=%-10zu compressed=%-10zu ratio=%.4fx  %s\n", n, comp,
               comp ? (double)(n * 2) / (double)comp : 0.0, ok ? "PASS" : "FAIL");
    CUDA_CHECK(cudaFree(d_blob));
    CUDA_CHECK(cudaFree(d_out));
    return ok;
}

int main(int argc, char** argv) {
    const size_t big_n = argc > 1 ? (size_t)strtoull(argv[1], nullptr, 10) : (size_t)16 * 1024 * 1024 + 3;
    printf("%s\n", warpgate_version_string());

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<uint16_t> host(big_n + 8);
    make_weights(host);
    uint16_t* d_src = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, host.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_src, host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // ---- correctness: odd tails, tiny sizes, misaligned input --------------------------------
    int pass = 1;
    const size_t sizes[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 255, 256, 257, 4095, 65537, 1000003};
    printf("round-trip (aligned input):\n");
    for (size_t n : sizes) {
        std::vector<uint16_t> expect(host.begin(), host.begin() + n);
        pass &= roundtrip(d_src, n, expect, stream, true);
    }
    printf("round-trip (input offset by 1..7 elements -> scalar load path):\n");
    for (size_t off = 1; off < 8; ++off) {
        const size_t n = 100003 + off;
        std::vector<uint16_t> expect(host.begin() + off, host.begin() + off + n);
        pass &= roundtrip(d_src + off, n, expect, stream, true);
    }
    {   // all 256 exponents present -> many outliers
        std::vector<uint16_t> all(65536);
        for (size_t i = 0; i < all.size(); ++i) all[i] = (uint16_t)i;
        uint16_t* d_all = nullptr;
        CUDA_CHECK(cudaMalloc(&d_all, all.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_all, all.data(), all.size() * 2, cudaMemcpyHostToDevice));
        printf("round-trip (every BF16 bit pattern):\n");
        pass &= roundtrip(d_all, all.size(), all, stream, true);
        CUDA_CHECK(cudaFree(d_all));
    }

    // ---- benchmark: two-phase API with preallocated buffers --------------------------------
    const size_t n = big_n;
    void* d_ws = nullptr;
    uint8_t* d_blob = nullptr;
    uint16_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, warpgate_workspace_bytes()));
    CUDA_CHECK(cudaMalloc(&d_blob, warpgate_compressed_bound(n)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(uint16_t)));

    uint32_t outliers = 0;
    WG_CHECK(warpgate_analyze_bf16_gpu(d_src, n, d_ws, &outliers, stream));
    const size_t comp = warpgate_compressed_size(n, outliers);

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    const int iters = 50;
    float ms = 0.0f;

    for (int i = 0; i < 5; ++i) {  // warm-up
        WG_CHECK(warpgate_build_exp_lut(d_src, n, d_ws, nullptr, nullptr, stream));
        WG_CHECK(warpgate_encode_bf16_gpu(d_src, n, d_ws, outliers, d_blob, comp, stream));
    }
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) {  // async path: histogram + top15 + encode, no host sync
        WG_CHECK(warpgate_build_exp_lut(d_src, n, d_ws, nullptr, nullptr, stream));
        WG_CHECK(warpgate_encode_bf16_gpu(d_src, n, d_ws, outliers, d_blob, comp, stream));
    }
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    const double enc_gbs = (double)n * 2.0 * iters / (ms * 1e-3) / 1e9;

    for (int i = 0; i < 5; ++i) WG_CHECK(warpgate_decompress_bf16_gpu(d_blob, comp, d_out, n, stream));
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) WG_CHECK(warpgate_decompress_bf16_gpu(d_blob, comp, d_out, n, stream));
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    const double dec_gbs = (double)n * 2.0 * iters / (ms * 1e-3) / 1e9;

    std::vector<uint16_t> got(n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * 2, cudaMemcpyDeviceToHost));
    const int bench_ok = memcmp(got.data(), host.data(), n * 2) == 0;
    pass &= bench_ok;

    printf("\nbenchmark n=%zu (%.2f MB): %.2f MB compressed, ratio %.4fx, outliers %u (%.4f%%)\n",
           n, n * 2 / 1e6, comp / 1e6, (double)n * 2 / comp, outliers, 100.0 * outliers / (double)n);
    printf("  encode (LUT histogram + top15 + encode): %8.2f GB/s\n", enc_gbs);
    printf("  decode (decode + outlier patch):         %8.2f GB/s   bit-exact: %s\n", dec_gbs,
           bench_ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_blob));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaStreamDestroy(stream));

    printf("\n%s\n", pass ? "ALL PASS" : "FAILURES DETECTED");
    return pass ? 0 : 1;
}
