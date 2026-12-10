"""Tensor-level WarpGate v7.1 API (GPU via the compiled extension, CPU via the numpy reference)."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch

from . import reference

try:  # the compiled CUDA extension is optional: CPU-only installs fall back to the reference codec
    from . import _C  # type: ignore[attr-defined]
    _C_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - depends on the build
    _C = None
    _C_IMPORT_ERROR = exc

_PACK_CHUNK = 1 << 20  # elements per chunk for GPU bit packing (multiple of 8)


def cuda_available() -> bool:
    """True when the compiled extension is importable and a CUDA device is present."""
    return _C is not None and torch.cuda.is_available()


def _require_ext() -> None:
    if _C is None:
        raise RuntimeError(
            "warpgate_torch._C is not built; install with `pip install --no-build-isolation .` "
            f"on a machine with nvcc (import error: {_C_IMPORT_ERROR})"
        )


def layout(n: int, outlier_count: int) -> dict:
    """Section offsets of a blob for n elements and the given outlier count."""
    return reference.layout(n, outlier_count)


def outlier_count_of(blob_nbytes: int, n: int) -> int:
    """Outlier count of an exact-size blob from its byte length."""
    base = reference.layout(n, 0)["outlier_index_offset"]
    count, rem = divmod(blob_nbytes - base, 5)
    if rem or count < 0 or count > n:
        raise ValueError(f"{blob_nbytes} bytes is not a valid WarpGate blob size for n={n}")
    return count


# ---- bit-exact codec ---------------------------------------------------------------------------

def compress(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact compress a bfloat16 tensor of any shape. Returns a 1-D uint8 blob on x's device.

    CUDA tensors use the GPU codec; CPU tensors use the numpy reference (same format)."""
    if x.dtype != torch.bfloat16:
        raise TypeError(f"WarpGate compresses torch.bfloat16 tensors, got {x.dtype}")
    if x.is_cuda:
        _require_ext()
        return _C.compress(x)
    bits = x.detach().contiguous().reshape(-1).view(torch.int16).numpy().view(np.uint16)
    return torch.frombuffer(bytearray(reference.encode_bf16(bits)), dtype=torch.uint8)


def decompress(blob: torch.Tensor, shape: Sequence[int], out: torch.Tensor | None = None) -> torch.Tensor:
    """Decompress a blob into a bfloat16 tensor of `shape` (on the blob's device)."""
    shape = tuple(int(s) for s in shape)
    if blob.is_cuda:
        _require_ext()
        if out is None:
            return _C.decompress(blob.contiguous(), list(shape))
        if tuple(out.shape) != shape:
            raise ValueError(f"out has shape {tuple(out.shape)}, expected {shape}")
        _C.decompress_into(blob.contiguous(), out)
        return out
    n = 1
    for s in shape:
        n *= s
    bits = reference.decode_bf16(blob.contiguous().numpy(), n)
    res = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).reshape(shape)
    if out is not None:
        out.copy_(res)
        return out
    return res


def build_exp_lut(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(lut256[256], top15_lut[16]) computed on-device by the shared-memory histogram kernel."""
    _require_ext()
    return _C.build_exp_lut(x.contiguous())


def fused_dot(blob: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """sum(decompress(blob) * x) without materialising the decompressed tensor (fp32 accumulate)."""
    _require_ext()
    return _C.fused_dot(blob, x)


# ---- error-bounded (WG-EB) helpers ---------------------------------------------------------------

def eb_quantize(x: torch.Tensor, drop_bits: int) -> torch.Tensor:
    """Clear the low `drop_bits` mantissa bits of a bfloat16 tensor (sign/exponent untouched)."""
    if not 0 <= drop_bits <= 7:
        raise ValueError("eb_drop_bits must be in [0, 7] for BF16")
    if drop_bits == 0:
        return x
    mask = (0xFFFF << drop_bits) & 0xFFFF
    if mask >= 0x8000:
        mask -= 0x10000  # as int16
    return (x.contiguous().view(torch.int16) & mask).view(torch.bfloat16)


def eb_squeeze_mantissa(mant: torch.Tensor, drop_bits: int) -> torch.Tensor:
    m = mant.to(torch.int32)
    return ((m & 1) | ((m >> (drop_bits + 1)) << 1)).to(torch.uint8)


def eb_expand_mantissa(vals: torch.Tensor, drop_bits: int) -> torch.Tensor:
    v = vals.to(torch.int32)
    return ((v & 1) | ((v >> 1) << (drop_bits + 1))).to(torch.uint8)


def pack_bits(vals: torch.Tensor, kb: int) -> torch.Tensor:
    """kb-bit values -> LSB-first bitstream (identical to numpy packbits(bitorder='little'))."""
    dev = vals.device
    n = vals.numel()
    shifts = torch.arange(kb, device=dev, dtype=torch.int32)
    weights = torch.tensor([1 << i for i in range(8)], device=dev, dtype=torch.int32)
    chunks = []
    for s in range(0, n, _PACK_CHUNK):
        v = vals[s:s + _PACK_CHUNK].to(torch.int32)
        bits = ((v.unsqueeze(1) >> shifts) & 1).reshape(-1)
        pad = (-bits.numel()) % 8
        if pad:
            bits = torch.nn.functional.pad(bits, (0, pad))
        chunks.append((bits.view(-1, 8) * weights).sum(dim=1).to(torch.uint8))
    if not chunks:
        return torch.empty(0, dtype=torch.uint8, device=dev)
    return torch.cat(chunks)


def unpack_bits(packed: torch.Tensor, kb: int, count: int) -> torch.Tensor:
    dev = packed.device
    shifts8 = torch.arange(8, device=dev, dtype=torch.int32)
    weights = torch.tensor([1 << i for i in range(kb)], device=dev, dtype=torch.int32)
    chunks = []
    for s in range(0, count, _PACK_CHUNK):
        c = min(_PACK_CHUNK, count - s)
        b0 = (s * kb) // 8  # exact: s is a multiple of 8
        nb = (c * kb + 7) // 8
        bits = ((packed[b0:b0 + nb].to(torch.int32).unsqueeze(1) >> shifts8) & 1).reshape(-1)
        bits = bits[: c * kb].reshape(c, kb)
        chunks.append((bits * weights).sum(dim=1).to(torch.uint8))
    if not chunks:
        return torch.empty(0, dtype=torch.uint8, device=dev)
    return torch.cat(chunks)
