// core_harness.cpp -- CPU emulation of the WarpGate v7.1 GPU pipeline using the *same*
// warpgate_core.h primitives and warpgate_format.h layout the CUDA kernels use.
// Verifies the bit-level logic (rotation, LUT ranking, nibble/mantissa packing, tails,
// outlier records, layout) without a GPU.
//
//   core_harness selftest
//   core_harness encode <in_u16.bin> <out_blob.bin>
//   core_harness decode <blob.bin> <out_u16.bin>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "warpgate_core.h"
#include "warpgate_format.h"

namespace {

void die(const char* msg) {
    std::fprintf(stderr, "FATAL: %s\n", msg);
    std::exit(2);
}

void store_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
uint32_t load_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// Emulates hist kernel + select kernel + header kernel + encode kernel (outlier slots in
// ascending order, which is one valid GPU ordering).
std::vector<uint8_t> encode(const uint16_t* in, uint64_t n) {
    uint32_t hist[256] = {0};
    for (uint64_t i = 0; i < n; ++i) hist[wg::rot_exp(in[i])]++;

    uint8_t lut256[256];
    uint8_t top15[16] = {0};
    uint64_t outliers = 0;
    for (uint32_t t = 0; t < 256; ++t) {
        const uint32_t rank = wg::exp_rank(hist, t);
        if (rank < 15) { top15[rank] = (uint8_t)t; lut256[t] = (uint8_t)rank; }
        else { lut256[t] = (uint8_t)wg::kSentinel; outliers += hist[t]; }
    }

    warpgate_layout_t L;
    if (warpgate_layout_compute(n, outliers, &L) != WARPGATE_OK) die("layout");
    std::vector<uint8_t> blob(L.total_bytes, 0);

    warpgate_header_t h;
    std::memset(&h, 0, sizeof(h));
    h.magic = WARPGATE_MAGIC;
    h.version = WARPGATE_FORMAT_VERSION;
    h.dtype = WARPGATE_DTYPE_BF16;
    h.num_elements = n;
    h.outlier_count = (uint32_t)outliers;
    std::memcpy(h.top15_lut, top15, 16);
    std::memcpy(blob.data(), &h, sizeof(h));

    uint32_t slot = 0;
    for (uint64_t v = 0; v < L.num_vec8; ++v) {
        uint32_t words[4] = {0, 0, 0, 0};
        const uint64_t base = v * 8;
        const uint32_t valid = (uint32_t)std::min<uint64_t>(8, n - base);
        for (uint32_t i = 0; i < valid; ++i) words[i >> 1] |= (uint32_t)in[base + i] << ((i & 1) * 16);
        uint32_t nib, lo, hi, om;
        wg::encode_vec8(words, valid, lut256, &nib, &lo, &hi, &om);
        store_u32(&blob[L.nibble_offset + 4 * v], nib);
        store_u32(&blob[L.mantissa_offset + 8 * v], lo);
        store_u32(&blob[L.mantissa_offset + 8 * v + 4], hi);
        for (int i = 0; i < 8; ++i) {
            if (!(om & (1u << i))) continue;
            if (slot >= outliers) die("outlier overflow");
            store_u32(&blob[L.outlier_index_offset + 4ull * slot], (uint32_t)(base + i));
            blob[L.outlier_exp_offset + slot] = wg::rot_exp(wg::lane16(words, i));
            ++slot;
        }
    }
    if (slot != outliers) die("outlier count mismatch between histogram and encoder");
    return blob;
}

// Emulates decode kernel + patch kernel (including the clamp of the outlier count).
bool decode(const uint8_t* blob, uint64_t bytes, uint64_t n, uint16_t* out) {
    if (bytes < WARPGATE_HEADER_BYTES) return false;
    warpgate_header_t h;
    std::memcpy(&h, blob, sizeof(h));
    if (warpgate_header_check(&h, n, bytes) != WARPGATE_OK) return false;
    warpgate_layout_t L;
    if (warpgate_layout_compute(n, 0, &L) != WARPGATE_OK) return false;
    for (uint64_t v = 0; v < L.num_vec8; ++v) {
        uint32_t words[4];
        wg::decode_vec8(load_u32(&blob[L.nibble_offset + 4 * v]), load_u32(&blob[L.mantissa_offset + 8 * v]),
                        load_u32(&blob[L.mantissa_offset + 8 * v + 4]), h.top15_lut, words);
        const uint64_t base = v * 8;
        const uint32_t valid = (uint32_t)std::min<uint64_t>(8, n - base);
        for (uint32_t i = 0; i < valid; ++i) out[base + i] = wg::lane16(words, (int)i);
    }
    uint64_t max_out = (bytes - L.outlier_index_offset) / 5;
    if (max_out > n) max_out = n;
    const uint32_t count = (uint32_t)std::min<uint64_t>(h.outlier_count, max_out);
    const uint8_t* mant = blob + L.mantissa_offset;
    const uint8_t* idx = blob + L.outlier_index_offset;
    const uint8_t* exps = idx + 4ull * count;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t j = load_u32(idx + 4ull * k);
        if (j < n) out[j] = wg::unrotate(exps[k], mant[j]);
    }
    return true;
}

// Reorders outlier records (GPU slot order is nondeterministic); decode must not care.
void shuffle_outliers(std::vector<uint8_t>& blob, uint64_t n, std::mt19937_64& rng) {
    warpgate_header_t h;
    std::memcpy(&h, blob.data(), sizeof(h));
    warpgate_layout_t L;
    if (warpgate_layout_compute(n, h.outlier_count, &L) != WARPGATE_OK) die("layout");
    std::vector<std::pair<uint32_t, uint8_t>> rec(h.outlier_count);
    for (uint32_t k = 0; k < h.outlier_count; ++k)
        rec[k] = {load_u32(&blob[L.outlier_index_offset + 4ull * k]), blob[L.outlier_exp_offset + k]};
    std::shuffle(rec.begin(), rec.end(), rng);
    for (uint32_t k = 0; k < h.outlier_count; ++k) {
        store_u32(&blob[L.outlier_index_offset + 4ull * k], rec[k].first);
        blob[L.outlier_exp_offset + k] = rec[k].second;
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int selftest() {
    std::mt19937_64 rng(1234);
    std::normal_distribution<float> gauss(0.0f, 0.02f);
    int failures = 0, cases = 0;

    auto check = [&](const std::vector<uint16_t>& x, const char* what) {
        ++cases;
        const uint64_t n = x.size();
        std::vector<uint8_t> blob = encode(x.data(), n);
        // basic invariants
        warpgate_header_t h;
        std::memcpy(&h, blob.data(), sizeof(h));
        warpgate_layout_t L;
        if (warpgate_layout_compute(n, h.outlier_count, &L) != WARPGATE_OK) die("layout");
        bool ok = L.total_bytes == blob.size() && (L.mantissa_offset % 16) == 0 && (L.outlier_index_offset % 16) == 0;
        // padding lanes must be zero code / zero mantissa
        for (uint64_t i = n; i < L.num_vec8 * 8; ++i) {
            const uint32_t nib = load_u32(&blob[L.nibble_offset + 4 * (i / 8)]);
            ok &= ((nib >> (4 * (i % 8))) & 0xF) == 0 && blob[L.mantissa_offset + i] == 0;
        }
        std::vector<uint16_t> y(n + 1, 0xABAB);
        ok &= decode(blob.data(), blob.size(), n, y.data());
        ok &= std::memcmp(x.data(), y.data(), n * 2) == 0 && y[n] == 0xABAB;
        // nondeterministic outlier order must decode identically
        shuffle_outliers(blob, n, rng);
        std::vector<uint16_t> z(n + 1, 0xABAB);
        ok &= decode(blob.data(), blob.size(), n, z.data());
        ok &= std::memcmp(x.data(), z.data(), n * 2) == 0;
        // decoding against a larger (bound-sized) buffer must also work
        std::vector<uint8_t> big(blob);
        big.resize(big.size() + 123, 0xEE);
        std::vector<uint16_t> w(n + 1, 0xABAB);
        ok &= decode(big.data(), big.size(), n, w.data());
        ok &= std::memcmp(x.data(), w.data(), n * 2) == 0;
        // wrong element count must be rejected
        if (n > 0) ok &= !decode(blob.data(), blob.size(), n - 1, w.data());
        if (!ok) {
            ++failures;
            std::printf("FAIL  %-28s n=%llu\n", what, (unsigned long long)n);
        }
        return blob.size();
    };

    const uint64_t sizes[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 255, 256, 257, 1023, 4097, 65543, 1000003};
    for (uint64_t n : sizes) {
        std::vector<uint16_t> x(n);
        for (auto& v : x) v = f32_to_bf16(gauss(rng));
        check(x, "gaussian");
        for (auto& v : x) v = 0x3F80;
        check(x, "constant");
        for (auto& v : x) v = (uint16_t)rng();
        check(x, "uniform random bits");
        for (uint64_t i = 0; i < n; ++i) x[i] = (uint16_t)(i * 0x0101u + 7);
        check(x, "sweep");
    }
    {   // every BF16 bit pattern: 256 exponents -> 241 outlier exponents
        std::vector<uint16_t> x(65536);
        for (uint32_t i = 0; i < 65536; ++i) x[i] = (uint16_t)i;
        check(x, "all bit patterns");
    }
    {   // weight-like tensor with specials sprinkled in, compression ratio sanity
        std::vector<uint16_t> x(1 << 20);
        for (auto& v : x) v = f32_to_bf16(gauss(rng));
        const uint16_t sp[] = {0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0000, 0x8000, 0x0001, 0x807F, 0x7F7F};
        for (uint16_t s : sp) x[rng() % x.size()] = s;
        const size_t bytes = check(x, "gaussian + specials");
        std::printf("gaussian(std=0.02) 1M elements: %zu -> %zu bytes, ratio %.4fx\n",
                    x.size() * 2, bytes, (double)(x.size() * 2) / (double)bytes);
    }
    std::printf("%d/%d cases passed\n", cases - failures, cases);
    std::printf("%s\n", failures ? "SELFTEST FAIL" : "SELFTEST PASS");
    return failures ? 1 : 0;
}

std::vector<uint8_t> read_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) die("cannot open input");
    std::vector<uint8_t> d;
    uint8_t buf[1 << 16];
    size_t r;
    while ((r = std::fread(buf, 1, sizeof(buf), f)) > 0) d.insert(d.end(), buf, buf + r);
    std::fclose(f);
    return d;
}

void write_file(const char* path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path, "wb");
    if (!f) die("cannot open output");
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) die("short write");
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "selftest") return selftest();
    if (argc == 4 && std::string(argv[1]) == "encode") {
        std::vector<uint8_t> raw = read_file(argv[2]);
        if (raw.size() % 2) die("input must be uint16");
        std::vector<uint16_t> x(raw.size() / 2);
        std::memcpy(x.data(), raw.data(), raw.size());
        std::vector<uint8_t> blob = encode(x.data(), x.size());
        write_file(argv[3], blob.data(), blob.size());
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "decode") {
        std::vector<uint8_t> blob = read_file(argv[2]);
        if (blob.size() < WARPGATE_HEADER_BYTES) die("short blob");
        warpgate_header_t h;
        std::memcpy(&h, blob.data(), sizeof(h));
        std::vector<uint16_t> y(h.num_elements);
        if (!decode(blob.data(), blob.size(), h.num_elements, y.data())) die("decode rejected blob");
        write_file(argv[3], y.data(), y.size() * 2);
        return 0;
    }
    std::fprintf(stderr, "usage: %s selftest | encode in out | decode in out\n", argv[0]);
    return 2;
}
