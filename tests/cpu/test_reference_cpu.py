"""CPU-only cross-check: numpy reference codec vs. the C++ emulation of the GPU kernels.

    python3 tests/cpu/test_reference_cpu.py build/core_harness

Checks (no GPU, no torch required):
  * reference encoder output is byte-identical to the kernel-core emulation
  * each decoder decodes the other's blobs bit-exactly
  * WG-EB pack/unpack path reproduces the quantized tensor exactly
"""

import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location("wg_reference", os.path.join(ROOT, "warpgate_torch", "reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def to_bf16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def main(harness: str) -> int:
    rng = np.random.default_rng(7)
    cases = {}
    for n in (0, 1, 7, 8, 9, 17, 1000, 65537, 1_000_003):
        cases[f"gauss n={n}"] = to_bf16(rng.normal(0, 0.02, n))
    cases["random bits"] = rng.integers(0, 65536, 300_001, dtype=np.uint16)
    cases["all patterns"] = np.arange(65536, dtype=np.uint16)
    w = to_bf16(rng.normal(0, 0.05, 2_000_005))
    w[rng.integers(0, w.size, 50)] = np.array([0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8000], dtype=np.uint16)[
        rng.integers(0, 5, 50)]
    cases["weights+specials"] = w

    failures = 0
    with tempfile.TemporaryDirectory() as td:
        fin, fblob, fout = (os.path.join(td, p) for p in ("in.bin", "blob.bin", "out.bin"))
        for name, x in cases.items():
            x.tofile(fin)
            subprocess.run([harness, "encode", fin, fblob], check=True)
            cpp_blob = open(fblob, "rb").read()
            py_blob = ref.encode_bf16(x)

            ok = cpp_blob == py_blob
            ok &= np.array_equal(ref.decode_bf16(cpp_blob, x.size), x)
            with open(fblob, "wb") as f:
                f.write(py_blob)
            subprocess.run([harness, "decode", fblob, fout], check=True)
            ok &= np.array_equal(np.fromfile(fout, dtype=np.uint16), x)

            # WG-EB: quantize -> encode -> squeeze+pack mantissa -> unpack+expand -> decode
            for d in (1, 3, 4, 7):
                q = ref.eb_quantize_bf16(x, d)
                blob = bytearray(ref.encode_bf16(q))
                count = ref.parse_header(blob)["outlier_count"]
                L = ref.layout(x.size, count)
                mo = L["mantissa_offset"]
                mant = np.frombuffer(bytes(blob[mo:mo + x.size]), dtype=np.uint8)
                packed = ref.pack_bits(ref.eb_squeeze_mantissa(mant, d), 8 - d)
                assert packed.size == (x.size * (8 - d) + 7) // 8
                restored = ref.eb_expand_mantissa(ref.unpack_bits(packed, 8 - d, x.size), d)
                ok &= np.array_equal(restored, mant)
                blob[mo:mo + x.size] = restored.tobytes()
                ok &= np.array_equal(ref.decode_bf16(bytes(blob), x.size), q)

            ratio = (2 * x.size / len(py_blob)) if x.size else 0.0
            print(f"{'PASS' if ok else 'FAIL'}  {name:<22} {len(py_blob):>10} bytes  ratio {ratio:.4f}x")
            failures += not ok

    # EB compression ratio estimate on Gaussian weights (4-bit drop)
    x = cases["weights+specials"]
    q = ref.eb_quantize_bf16(x, 4)
    blob = ref.encode_bf16(q)
    count = ref.parse_header(blob)["outlier_count"]
    L = ref.layout(x.size, count)
    packed_bytes = (x.size * 4 + 7) // 8
    eb_size = L["mantissa_offset"] + packed_bytes + (-packed_bytes) % 16 + (L["total_bytes"] - L["outlier_index_offset"])
    xf = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    qf = (q.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    finite = np.isfinite(xf) & np.isfinite(qf)
    cos = float(np.dot(xf[finite], qf[finite]) / (np.linalg.norm(xf[finite]) * np.linalg.norm(qf[finite])))
    print(f"WG-EB 4-bit on synthetic weights: ratio {2 * x.size / eb_size:.4f}x, cosine {cos:.6f}")

    print("CPU REFERENCE CROSS-CHECK", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "core_harness")))
