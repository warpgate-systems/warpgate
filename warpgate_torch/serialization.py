"""
SafeTensors-style container for WarpGate-compressed state dicts (``.wgst``).

Layout (same framing as SafeTensors):
    [u64 little-endian header length][JSON header, space-padded][data]
Each tensor entry carries the usual ``dtype`` / ``shape`` / ``data_offsets`` plus a ``codec``:
    "raw"      bytes stored verbatim (non-BF16 tensors, or BF16 tensors that do not shrink)
    "wg71"     WarpGate v7.1 bit-exact blob
    "wg71-eb"  WG-EB blob: low `eb_drop_bits` mantissa bits dropped, mantissa plane bit-packed
Data segments start on 64-byte boundaries so blobs can be decoded in place after one H2D copy.
Because ``data_offsets`` point at compressed bytes, the stock ``safetensors`` loader cannot read
these files; use :func:`load_file` (same signature as ``safetensors.torch.load_file``).
"""

from __future__ import annotations

import json
import os
import struct
from typing import Dict, Optional

import numpy as np
import torch

from . import core, reference

FORMAT_TAG = "warpgate-wgst"
FORMAT_VERSION = "7.1"
ALIGN = 64

_DTYPE_TO_ST = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.bool: "BOOL",
}
for _attr, _code in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2"),
                     ("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64")):
    if hasattr(torch, _attr):
        _DTYPE_TO_ST[getattr(torch, _attr)] = _code
_ST_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ST.items()}


def _align(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def _raw_bytes(x: torch.Tensor) -> torch.Tensor:
    return x.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def _encode_bf16(x: torch.Tensor, eb_drop_bits: int):
    """Returns (payload uint8 CPU tensor, info dict) for a non-empty bfloat16 tensor."""
    flat = x.detach().contiguous().reshape(-1)
    n = flat.numel()
    use_gpu = flat.is_cuda or core.cuda_available()
    if use_gpu and not flat.is_cuda:
        flat = flat.cuda()
    if not use_gpu:
        flat = flat.cpu()
    flat = core.eb_quantize(flat, eb_drop_bits)

    if use_gpu:
        core._require_ext()
        with torch.cuda.device(flat.device):
            blob = core._C.compress(flat)
    else:
        bits = flat.view(torch.int16).numpy().view(np.uint16)
        blob = torch.frombuffer(bytearray(reference.encode_bf16(bits)), dtype=torch.uint8)

    count = core.outlier_count_of(blob.numel(), n)
    L = reference.layout(n, count)
    info = {"codec": "wg71", "outliers": count, "blob_bytes": L["total_bytes"]}

    if eb_drop_bits:
        mo, io = L["mantissa_offset"], L["outlier_index_offset"]
        mant = blob[mo:mo + n]
        if blob.is_cuda:
            packed = core.pack_bits(core.eb_squeeze_mantissa(mant, eb_drop_bits), 8 - eb_drop_bits)
        else:
            packed = torch.from_numpy(reference.pack_bits(
                reference.eb_squeeze_mantissa(mant.numpy(), eb_drop_bits), 8 - eb_drop_bits))
        pad = (-packed.numel()) % 16
        parts = [blob[:mo], packed.to(blob.device)]
        if pad:
            parts.append(torch.zeros(pad, dtype=torch.uint8, device=blob.device))
        parts.append(blob[io:])
        blob = torch.cat(parts)
        info.update(codec="wg71-eb", eb_drop_bits=eb_drop_bits, mantissa_packed_bytes=int(packed.numel()))

    payload = blob.cpu()
    if payload.numel() >= 2 * n:  # not worth it: store the (possibly EB-quantized) values raw
        raw_info = {"codec": "raw"}
        if eb_drop_bits:
            raw_info["eb_drop_bits"] = eb_drop_bits
        return _raw_bytes(flat), raw_info
    return payload, info


def save_file(tensors: Dict[str, torch.Tensor], filename: str | os.PathLike,
              metadata: Optional[Dict[str, str]] = None, eb_drop_bits: int = 0) -> None:
    """Save a state dict. BF16 tensors are WarpGate-compressed (bit-exact when eb_drop_bits=0;
    WG-EB with sign+exponent lossless and the low `eb_drop_bits` mantissa bits dropped otherwise).
    Other dtypes are stored raw. Compression runs on the GPU when available."""
    if not isinstance(eb_drop_bits, int) or not 0 <= eb_drop_bits <= 7:
        raise ValueError("eb_drop_bits must be an int in [0, 7]")
    meta = {}
    if metadata:
        for k, v in metadata.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise TypeError("metadata must map str -> str")
            meta[k] = v
    meta.update({"format": FORMAT_TAG, "warpgate_version": FORMAT_VERSION, "eb_drop_bits": str(eb_drop_bits)})

    header: Dict[str, object] = {}
    payloads = []
    offset = 0
    for name in sorted(tensors):
        if name == "__metadata__":
            raise ValueError("'__metadata__' is reserved")
        t = tensors[name]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name!r} is not a torch.Tensor")
        if t.dtype not in _DTYPE_TO_ST:
            raise TypeError(f"{name!r}: unsupported dtype {t.dtype}")
        if t.dtype == torch.bfloat16 and t.numel() > 0:
            payload, info = _encode_bf16(t, eb_drop_bits)
        else:
            payload, info = _raw_bytes(t), {"codec": "raw"}
        offset = _align(offset)
        end = offset + payload.numel()
        entry = {"dtype": _DTYPE_TO_ST[t.dtype], "shape": list(t.shape), "data_offsets": [offset, end]}
        entry.update(info)
        header[name] = entry
        payloads.append((offset, payload))
        offset = end
    header["__metadata__"] = meta

    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * ((-(8 + len(hbytes))) % ALIGN)

    tmp = f"{os.fspath(filename)}.tmp-{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        pos = 0
        for off, payload in payloads:
            if off > pos:
                f.write(b"\0" * (off - pos))
            f.write(payload.numpy().tobytes() if payload.numel() else b"")
            pos = off + payload.numel()
    os.replace(tmp, filename)


def _read_header(f):
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("file too short for a WarpGate header")
    (hlen,) = struct.unpack("<Q", raw)
    if hlen > 100 * 1024 * 1024:
        raise ValueError("implausible header length")
    header = json.loads(f.read(hlen).decode("utf-8"))
    meta = header.pop("__metadata__", {}) or {}
    if meta.get("format") != FORMAT_TAG:
        raise ValueError("not a WarpGate .wgst file (missing format tag)")
    return header, meta, 8 + hlen


def load_metadata(filename: str | os.PathLike) -> Dict[str, str]:
    with open(filename, "rb") as f:
        _, meta, _ = _read_header(f)
    return meta


def _decode_entry(name, info, host: torch.Tensor, buf: torch.Tensor, on_gpu: bool) -> torch.Tensor:
    dtype = _ST_TO_DTYPE.get(info["dtype"])
    if dtype is None:
        raise ValueError(f"{name!r}: unsupported dtype {info['dtype']}")
    shape = [int(s) for s in info["shape"]]
    n = 1
    for s in shape:
        n *= s
    s, e = (int(v) for v in info["data_offsets"])
    if not 0 <= s <= e <= buf.numel():
        raise ValueError(f"{name!r}: data_offsets out of range")
    codec = info.get("codec", "raw")

    if codec == "raw":
        itemsize = torch.empty((), dtype=dtype).element_size()
        if e - s != n * itemsize:
            raise ValueError(f"{name!r}: raw size mismatch")
        if n == 0:
            return torch.empty(shape, dtype=dtype, device=buf.device)
        return buf[s:e].view(dtype).reshape(shape).clone()

    if codec not in ("wg71", "wg71-eb") or dtype != torch.bfloat16:
        raise ValueError(f"{name!r}: unknown codec {codec!r} for dtype {info['dtype']}")

    hdr = reference.parse_header(host[s:s + reference.HEADER_BYTES].numpy())
    count = int(info["outliers"])
    if hdr["num_elements"] != n or hdr["outlier_count"] != count:
        raise ValueError(f"{name!r}: blob header does not match the file header")
    L = reference.layout(n, count)
    seg = buf[s:e]

    if codec == "wg71":
        if e - s != L["total_bytes"]:
            raise ValueError(f"{name!r}: blob size mismatch")
        blob = seg
    else:
        d = int(info["eb_drop_bits"])
        P = int(info["mantissa_packed_bytes"])
        mo, io = L["mantissa_offset"], L["outlier_index_offset"]
        p16 = P + (-P) % 16
        if not 0 < d <= 7 or e - s != mo + p16 + (L["total_bytes"] - io) or P != (n * (8 - d) + 7) // 8:
            raise ValueError(f"{name!r}: WG-EB segment size mismatch")
        blob = torch.zeros(L["total_bytes"], dtype=torch.uint8, device=buf.device)
        blob[:mo] = seg[:mo]
        if on_gpu:
            vals = core.unpack_bits(seg[mo:mo + P], 8 - d, n)
            blob[mo:mo + n] = core.eb_expand_mantissa(vals, d)
        else:
            vals = reference.unpack_bits(seg[mo:mo + P].numpy(), 8 - d, n)
            blob[mo:mo + n] = torch.from_numpy(reference.eb_expand_mantissa(vals, d))
        blob[io:] = seg[mo + p16:]

    return core.decompress(blob, shape)


def load_file(filename: str | os.PathLike, device: str | int | torch.device = "cuda") -> Dict[str, torch.Tensor]:
    """Load a ``.wgst`` file into a dict of tensors on `device` (bit-exact for lossless files).

    The data section is read once into pinned memory, copied to the GPU in one transfer and
    decoded in place. Without CUDA, decoding falls back to the numpy reference (device='cpu')."""
    if isinstance(device, int):
        device = f"cuda:{device}"
    target = torch.device(device)
    on_gpu = core.cuda_available()
    if target.type == "cuda" and not on_gpu:
        raise RuntimeError("device='cuda' requested but CUDA or the compiled warpgate extension is unavailable")
    gpu_dev = target if target.type == "cuda" else torch.device("cuda") if on_gpu else None

    with open(filename, "rb") as f:
        header, _, data_start = _read_header(f)
        f.seek(0, os.SEEK_END)
        size = f.tell() - data_start
        f.seek(data_start)
        host = torch.empty(size, dtype=torch.uint8, pin_memory=bool(on_gpu and size > 0))
        if size:
            view = memoryview(host.numpy())
            got = 0
            while got < size:
                r = f.readinto(view[got:])
                if not r:
                    raise ValueError("unexpected end of file")
                got += r

    if on_gpu:
        with torch.cuda.device(gpu_dev):
            buf = host.to(gpu_dev, non_blocking=True)
            out = {name: _decode_entry(name, info, host, buf, True) for name, info in header.items()}
        if target.type != "cuda":
            out = {k: v.to(target) for k, v in out.items()}
        return out
    return {name: _decode_entry(name, info, host, host, False).to(target) for name, info in header.items()}
