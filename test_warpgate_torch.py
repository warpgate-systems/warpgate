#!/usr/bin/env python3
"""
End-to-end verification + benchmark of warpgate_torch on a CUDA GPU.

    pip install --no-build-isolation .          # builds warpgate_torch._C
    pip install safetensors huggingface_hub
    python test_warpgate_torch.py                                  # downloads Qwen2.5-0.5B-Instruct
    python test_warpgate_torch.py --safetensors /path/model.safetensors

Checks (exit code 0 only if all pass):
  1. synthetic edge cases: every BF16 bit pattern, lengths 0..64, NaN/Inf/denormal/-0,
     misaligned views (scalar-load path), N-D shapes, on-device LUT == reference LUT
  2. every BF16 tensor of the model round-trips bit-exactly (torch.equal on int16 views),
     plus odd-length / misaligned slices of each tensor (n-1..n-7, offset 1, offset 3 & tail -5)
  3. GPU <-> CPU reference cross-decoding (format compatibility)
  4. fused register-decode dot product vs float64 reference
  5. save_file / load_file lossless round trip of the full state dict
  6. WG-EB (eb_drop_bits=4): exact match with eb_quantize(), cosine similarity, ratio
Then reports end-to-end PyTorch GPU encode/decode throughput.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch

import warpgate_torch as wg
from warpgate_torch import reference

FAILURES: list[str] = []


def check(cond: bool, what: str) -> bool:
    if not cond:
        FAILURES.append(what)
        print(f"  FAIL: {what}")
    return cond


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-level equality (torch.equal on int16 views so NaN payloads compare exactly)."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.dtype == torch.bfloat16:
        return torch.equal(a.reshape(-1).view(torch.int16), b.reshape(-1).view(torch.int16))
    return torch.equal(a, b)


def roundtrip_ok(x: torch.Tensor) -> tuple[bool, int]:
    blob = wg.compress(x)
    y = wg.decompress(blob, x.shape)
    return bits_equal(x.contiguous(), y), blob.numel()


def cuda_time(fn, iters: int, warmup: int = 3) -> float:
    """Average seconds per call measured with CUDA events on the current stream."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3 / iters


# ---------------------------------------------------------------------------------------------

def test_synthetic(dev: torch.device) -> None:
    print("\n[1] synthetic edge cases")
    g = torch.Generator(device="cpu").manual_seed(0)

    allbits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(dev)
    ok, nbytes = roundtrip_ok(allbits)
    check(ok, "every BF16 bit pattern")
    print(f"  all 65536 bit patterns: {'PASS' if ok else 'FAIL'} ({nbytes} bytes)")

    base = (torch.randn(1 << 16, generator=g) * 0.02).to(torch.bfloat16)
    specials = torch.tensor([0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0000, 0x8000, 0x0001, 0x807F, 0x7F7F],
                            dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    base[torch.randperm(base.numel(), generator=g)[: specials.numel()]] = specials
    base = base.to(dev)

    bad = [n for n in range(0, 65) if not roundtrip_ok(base[:n])[0]]
    check(not bad, f"lengths 0..64 (failed: {bad})")
    bad = [off for off in range(1, 8) if not roundtrip_ok(base[off:off + 4099])[0]]
    check(not bad, f"misaligned views (failed offsets: {bad})")
    for shape in [(3, 5, 7), (17, 1), (2, 3, 4, 5), (1,), ()]:
        n = math.prod(shape)
        check(roundtrip_ok(base[:n].reshape(shape))[0], f"shape {shape}")
    x = base[: 64 * 33].reshape(64, 33).t()  # non-contiguous input
    y = wg.decompress(wg.compress(x), x.shape)
    check(bits_equal(x.contiguous(), y), "non-contiguous input")

    lut256, top15 = wg.build_exp_lut(base)
    r_lut, r_top, _ = reference.build_exp_lut(base.view(torch.int16).cpu().numpy().view(np.uint16))
    check(np.array_equal(lut256.cpu().numpy(), r_lut) and np.array_equal(top15.cpu().numpy(), r_top),
          "on-device top-15 LUT matches reference")

    dec_into = torch.empty_like(base)
    wg.decompress(wg.compress(base), base.shape, out=dec_into)
    check(bits_equal(base, dec_into), "decompress(out=...)")

    blob = wg.compress(base)
    check(wg.layout(base.numel(), wg.core.outlier_count_of(blob.numel(), base.numel())) ==
          dict(wg.core._C.layout(base.numel(), wg.core.outlier_count_of(blob.numel(), base.numel()))),
          "Python layout() == C ABI layout()")
    print("  lengths 0..64, misaligned views, N-D shapes, LUT, layout: done")


def load_model_tensors(args, dev: torch.device):
    from safetensors.torch import load_file as st_load

    path = args.safetensors
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(args.model, "model.safetensors")
    print(f"\nloading {path}")
    sd = st_load(path, device=str(dev))
    return sd, path


def test_model(sd: dict, path: str, dev: torch.device, args) -> None:
    bf16 = {k: v for k, v in sd.items() if v.dtype == torch.bfloat16}
    print(f"\n[2] per-tensor bit-exact round trip: {len(bf16)} BF16 tensors "
          f"({sum(v.numel() for v in bf16.values()) * 2 / 1e6:.2f} MB)")
    raw_total = comp_total = 0
    odd_cases = 0
    for name, w in bf16.items():
        ok, nbytes = roundtrip_ok(w)
        check(ok, f"tensor {name}")
        raw_total += w.numel() * 2
        comp_total += nbytes
        flat = w.reshape(-1)
        n = flat.numel()
        views = [flat[: n - k] for k in range(1, 8) if n - k > 0] + [flat[1:], flat[3: max(3, n - 5)]]
        for v in views:
            odd_cases += 1
            check(roundtrip_ok(v)[0], f"odd/misaligned slice of {name} (n={v.numel()})")
    print(f"  {len(bf16)} tensors + {odd_cases} odd-length/misaligned slices checked")
    print(f"  per-tensor lossless ratio: {raw_total / 1e6:.2f} MB -> {comp_total / 1e6:.2f} MB "
          f"= {raw_total / comp_total:.4f}x")

    print("\n[3] GPU <-> CPU reference cross-decoding")
    names = sorted(bf16, key=lambda k: bf16[k].numel())
    for name in [names[0], names[len(names) // 2], names[-1]]:
        w = bf16[name].reshape(-1)
        bits = w.view(torch.int16).cpu().numpy().view(np.uint16)
        gpu_blob = wg.compress(w)
        cpu_dec = reference.decode_bf16(gpu_blob.cpu().numpy(), w.numel())
        ref_blob = torch.frombuffer(bytearray(reference.encode_bf16(bits)), dtype=torch.uint8).to(dev)
        gpu_dec = wg.decompress(ref_blob, w.shape)
        same_size = gpu_blob.numel() == ref_blob.numel()
        ok = np.array_equal(cpu_dec, bits) and bits_equal(gpu_dec, w) and same_size
        check(ok, f"cross-decode {name}")
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")

    print("\n[4] fused register-decode dot product")
    w = bf16[names[-1]].reshape(-1)
    x = torch.randn(w.numel(), device=dev, dtype=torch.float32)
    got = wg.fused_dot(wg.compress(w), x).item()
    exact = torch.dot(w.double(), x.double()).item()
    scale = torch.dot(w.double().abs(), x.double().abs()).item()
    err = abs(got - exact) / max(scale, 1e-30)
    check(err < 1e-5, f"fused dot relative error {err:.2e}")
    print(f"  fused={got:.6f} reference={exact:.6f} rel.err={err:.2e}")

    with tempfile.TemporaryDirectory() as td:
        print("\n[5] save_file / load_file (lossless)")
        f_wg = os.path.join(td, "model.wgst")
        t0 = time.perf_counter()
        wg.save_file(sd, f_wg)
        t_save = time.perf_counter() - t0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sd2 = wg.load_file(f_wg, device=str(dev))
        torch.cuda.synchronize()
        t_load = time.perf_counter() - t0
        ok = sd.keys() == sd2.keys() and all(bits_equal(sd[k], sd2[k]) for k in sd)
        check(ok, "save_file/load_file lossless round trip")
        src_size, wg_size = os.path.getsize(path), os.path.getsize(f_wg)
        print(f"  {'PASS' if ok else 'FAIL'}: {src_size / 1e6:.2f} MB safetensors -> {wg_size / 1e6:.2f} MB .wgst "
              f"({src_size / wg_size:.4f}x), save {t_save:.2f}s, load+decode {t_load:.2f}s")
        del sd2

        print("\n[6] WG-EB error-bounded mode (eb_drop_bits=4)")
        f_eb = os.path.join(td, "model_eb4.wgst")
        wg.save_file(sd, f_eb, eb_drop_bits=4)
        sd3 = wg.load_file(f_eb, device=str(dev))
        exact_q = all(bits_equal(sd3[k], wg.eb_quantize(sd[k], 4) if sd[k].dtype == torch.bfloat16 else sd[k])
                      for k in sd)
        check(exact_q, "WG-EB decode == eb_quantize(original)")
        dot = na = nb = 0.0  # global cosine over all BF16 weights, accumulated per tensor
        for k in bf16:
            a, b = sd[k].reshape(-1).double(), sd3[k].reshape(-1).double()
            fin = torch.isfinite(a) & torch.isfinite(b)
            a, b = a[fin], b[fin]
            dot += torch.dot(a, b).item()
            na += torch.dot(a, a).item()
            nb += torch.dot(b, b).item()
        cos = dot / math.sqrt(na * nb)
        eb_size = os.path.getsize(f_eb)
        print(f"  {'PASS' if exact_q else 'FAIL'}: {src_size / 1e6:.2f} MB -> {eb_size / 1e6:.2f} MB "
              f"({src_size / eb_size:.4f}x), cosine similarity {cos:.6f}")
        del sd3


def benchmark(sd: dict, dev: torch.device, args) -> None:
    bf16 = [v.reshape(-1) for v in sd.values() if v.dtype == torch.bfloat16]
    flat = torch.cat(bf16)
    if args.bench_mb > 0:
        flat = flat[: int(args.bench_mb * 1e6 / 2)].contiguous()
    n = flat.numel()
    nbytes = n * 2
    print(f"\n[bench] {nbytes / 1e6:.2f} MB contiguous BF16 ({n} elements), {args.iters} iterations")

    ws = wg.core._C.make_workspace(flat)
    count = wg.core._C.analyze(flat, ws)
    blob = torch.empty(wg.layout(n, count)["total_bytes"], dtype=torch.uint8, device=dev)
    out = torch.empty_like(flat)

    def enc_kernels():
        c = wg.core._C.analyze(flat, ws)          # histogram + top-15 LUT + outlier-count readback
        wg.core._C.encode_into(flat, ws, c, blob)  # async encode into preallocated blob

    t_enc = cuda_time(enc_kernels, args.iters)
    t_comp = cuda_time(lambda: wg.compress(flat), args.iters)
    t_dec = cuda_time(lambda: wg.decompress(blob, flat.shape, out=out), args.iters)
    t_decn = cuda_time(lambda: wg.decompress(blob, flat.shape), args.iters)
    x = torch.randn(n, device=dev, dtype=torch.float32)
    t_dot = cuda_time(lambda: wg.fused_dot(blob, x), args.iters)
    t_copy = cuda_time(lambda: out.copy_(flat), args.iters)

    check(bits_equal(out, flat), "benchmark decode output bit-exact")
    gbs = lambda t: nbytes / t / 1e9
    print(f"  ratio {nbytes / blob.numel():.4f}x ({blob.numel() / 1e6:.2f} MB), outliers {count} "
          f"({100 * count / n:.4f}%)")
    print(f"  encode  analyze+encode_into (prealloc, 1 sync)  {gbs(t_enc):8.2f} GB/s")
    print(f"  encode  wg.compress() end-to-end (alloc + sync) {gbs(t_comp):8.2f} GB/s")
    print(f"  decode  wg.decompress(out=prealloc)             {gbs(t_dec):8.2f} GB/s")
    print(f"  decode  wg.decompress() end-to-end (alloc)      {gbs(t_decn):8.2f} GB/s")
    print(f"  fused   decode+dot (no decompression buffer)    {gbs(t_dot):8.2f} GB/s")
    print(f"  ref     torch copy_ (device memcpy, same bytes) {gbs(t_copy):8.2f} GB/s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--safetensors", default=None, help="local .safetensors file (skips download)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--bench-mb", type=float, default=0.0, help="cap benchmark size in MB (0 = whole model)")
    ap.add_argument("--synthetic-only", action="store_true")
    args = ap.parse_args()

    if not wg.cuda_available():
        print(f"warpgate_torch loaded from: {os.path.dirname(wg.__file__)}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        print(f"warpgate_torch._C import error: {wg.core._C_IMPORT_ERROR}")
        print("If the package was loaded from the source tree, build the extension in place:\n"
              "  python setup.py build_ext --inplace")
        return 2
    dev = torch.device("cuda")
    p = torch.cuda.get_device_properties(dev)
    print(f"warpgate_torch {wg.__version__} | {wg.core._C.version()} | torch {torch.__version__} | "
          f"{p.name} sm_{p.major}{p.minor}")

    test_synthetic(dev)
    if not args.synthetic_only:
        sd, path = load_model_tensors(args, dev)
        test_model(sd, path, dev, args)
        benchmark(sd, dev, args)

    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed")
        for f in FAILURES[:20]:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASS (bit-exact)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
