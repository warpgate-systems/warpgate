"""
CPU reference implementation of the WarpGate v7.1 BF16 blob format (numpy only).

It produces byte-identical blobs to the GPU encoder except for the order of the outlier records
(the GPU allocates outlier slots with atomics; this reference emits them in ascending index
order). Both decoders accept either ordering. Used for:
  * cross-checking the GPU codec (``test_warpgate_torch.py``),
  * CPU-only ``save_file`` / ``load_file`` fallback when CUDA is unavailable.

Also contains the original v7.1 CPU/edge plane coder (``WarpGateV7_1Engine``).
"""

from __future__ import annotations

import struct
from collections import Counter
from typing import Dict

import numpy as np

MAGIC = 0x31544757
FORMAT_VERSION = 0x0701
DTYPE_BF16 = 1
HEADER_BYTES = 64
SECTION_ALIGN = 16
SENTINEL = 0x0F
MAX_ELEMENTS = 0xFFFFFFFF

_HEADER_STRUCT = struct.Struct("<IHHQII16s24s")
assert _HEADER_STRUCT.size == HEADER_BYTES


def _round_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def layout(n: int, outlier_count: int) -> Dict[str, int]:
    """Section offsets of a blob (mirrors warpgate_layout_compute in warpgate_format.h)."""
    if n < 0 or n > MAX_ELEMENTS:
        raise ValueError(f"element count {n} out of range")
    if outlier_count < 0 or outlier_count > n:
        raise ValueError(f"outlier count {outlier_count} out of range for n={n}")
    nv = (n + 7) // 8
    nib_off = HEADER_BYTES
    nib_bytes = 4 * nv
    mant_off = nib_off + _round_up(nib_bytes, SECTION_ALIGN)
    mant_bytes = 8 * nv
    idx_off = mant_off + _round_up(mant_bytes, SECTION_ALIGN)
    exp_off = idx_off + 4 * outlier_count
    return {
        "num_elements": n,
        "num_vec8": nv,
        "outlier_count": outlier_count,
        "nibble_offset": nib_off,
        "nibble_bytes": nib_bytes,
        "mantissa_offset": mant_off,
        "mantissa_bytes": mant_bytes,
        "outlier_index_offset": idx_off,
        "outlier_exp_offset": exp_off,
        "total_bytes": exp_off + outlier_count,
    }


def parse_header(blob) -> Dict[str, object]:
    raw = bytes(memoryview(blob)[:HEADER_BYTES])
    if len(raw) < HEADER_BYTES:
        raise ValueError("blob shorter than the 64-byte WarpGate header")
    magic, version, dtype, n, count, flags, top15, _ = _HEADER_STRUCT.unpack(raw)
    if magic != MAGIC or version != FORMAT_VERSION or dtype != DTYPE_BF16:
        raise ValueError("not a WarpGate v7.1 BF16 blob")
    if n > MAX_ELEMENTS or count > n:
        raise ValueError("corrupt WarpGate header")
    return {"num_elements": n, "outlier_count": count, "flags": flags, "top15_lut": bytes(top15)}


# ---- bit helpers --------------------------------------------------------------------------------

def rot_exp(u16: np.ndarray) -> np.ndarray:
    return ((u16 >> 7) & 0xFF).astype(np.uint8)


def rot_mant(u16: np.ndarray) -> np.ndarray:
    return (((u16 & 0x7F) << 1) | (u16 >> 15)).astype(np.uint8)


def unrotate(e: np.ndarray, m: np.ndarray) -> np.ndarray:
    r = (e.astype(np.uint16) << 8) | m.astype(np.uint16)
    return ((r >> 1) | ((r & 1) << 15)).astype(np.uint16)


def build_exp_lut(u16: np.ndarray):
    """(lut256, top15_lut, outlier_count) with the GPU's deterministic tie-break."""
    hist = np.bincount(rot_exp(u16), minlength=256).astype(np.int64)
    order = np.lexsort((np.arange(256), -hist))  # count desc, then exponent asc
    top15 = np.zeros(16, dtype=np.uint8)
    top15[:15] = order[:15]
    lut256 = np.full(256, SENTINEL, dtype=np.uint8)
    lut256[order[:15]] = np.arange(15, dtype=np.uint8)
    outliers = int(hist[order[15:]].sum())
    return lut256, top15, outliers


# ---- codec ----------------------------------------------------------------------------------------

def encode_bf16(bits) -> bytes:
    """Encode BF16 bit patterns (any uint16/int16 array-like) to a WarpGate v7.1 blob."""
    u16 = np.ascontiguousarray(np.asarray(bits).reshape(-1)).view(np.uint16)
    n = int(u16.size)
    if n > MAX_ELEMENTS:
        raise ValueError("WarpGate supports at most 2^32-1 elements per tensor")
    lut256, top15, count = build_exp_lut(u16)
    L = layout(n, count)
    nv = L["num_vec8"]

    exps = rot_exp(u16)
    codes = np.zeros(nv * 8, dtype=np.uint32)
    codes[:n] = lut256[exps]
    mant = np.zeros(nv * 8, dtype=np.uint8)
    mant[:n] = rot_mant(u16)

    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, :]
    nibbles = np.bitwise_or.reduce(codes.reshape(nv, 8) << shifts, axis=1).astype("<u4") if nv else \
        np.zeros(0, dtype="<u4")

    out_idx = np.nonzero(codes[:n] == SENTINEL)[0].astype("<u4")
    assert out_idx.size == count

    blob = bytearray(L["total_bytes"])
    blob[:HEADER_BYTES] = _HEADER_STRUCT.pack(MAGIC, FORMAT_VERSION, DTYPE_BF16, n, count, 0,
                                              top15.tobytes(), bytes(24))
    blob[L["nibble_offset"]:L["nibble_offset"] + L["nibble_bytes"]] = nibbles.tobytes()
    blob[L["mantissa_offset"]:L["mantissa_offset"] + L["mantissa_bytes"]] = mant.tobytes()
    blob[L["outlier_index_offset"]:L["outlier_exp_offset"]] = out_idx.tobytes()
    blob[L["outlier_exp_offset"]:L["total_bytes"]] = exps[out_idx].tobytes()
    return bytes(blob)


def decode_bf16(blob, n: int | None = None) -> np.ndarray:
    """Decode a blob (bytes / bytearray / uint8 array) to a uint16 array of BF16 bit patterns."""
    buf = np.frombuffer(memoryview(blob), dtype=np.uint8)
    hdr = parse_header(buf)
    if n is not None and hdr["num_elements"] != n:
        raise ValueError(f"blob holds {hdr['num_elements']} elements, expected {n}")
    n = int(hdr["num_elements"])
    count = int(hdr["outlier_count"])
    L = layout(n, count)
    if buf.size < L["total_bytes"]:
        raise ValueError("truncated WarpGate blob")
    nv = L["num_vec8"]
    top15 = np.frombuffer(hdr["top15_lut"], dtype=np.uint8)

    nib = buf[L["nibble_offset"]:L["nibble_offset"] + L["nibble_bytes"]].view("<u4")
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, :]
    codes = ((nib[:, None] >> shifts) & 0xF).reshape(-1)[:n] if nv else np.zeros(0, dtype=np.uint32)
    mant = buf[L["mantissa_offset"]:L["mantissa_offset"] + n]
    out = unrotate(top15[codes], mant)

    if count:
        idx = buf[L["outlier_index_offset"]:L["outlier_exp_offset"]].view("<u4")
        exps = buf[L["outlier_exp_offset"]:L["total_bytes"]]
        if int(idx.max()) >= n:
            raise ValueError("corrupt WarpGate blob: outlier index out of range")
        out[idx] = unrotate(exps, mant[idx])
    return out


# ---- error-bounded (WG-EB) helpers -------------------------------------------------------------

def eb_quantize_bf16(bits: np.ndarray, drop_bits: int) -> np.ndarray:
    """Clear the low `drop_bits` (0..7) mantissa bits; sign + exponent stay lossless."""
    if not 0 <= drop_bits <= 7:
        raise ValueError("eb_drop_bits must be in [0, 7] for BF16")
    u16 = np.asarray(bits).view(np.uint16)
    return (u16 & np.uint16((0xFFFF << drop_bits) & 0xFFFF)).astype(np.uint16)


def eb_squeeze_mantissa(mant: np.ndarray, drop_bits: int) -> np.ndarray:
    """Rotated mantissa byte (m7<<1 | sign) with zeroed low bits -> (8-drop_bits)-bit value."""
    m = mant.astype(np.uint8)
    return ((m & 1) | ((m >> (drop_bits + 1)) << 1)).astype(np.uint8)


def eb_expand_mantissa(vals: np.ndarray, drop_bits: int) -> np.ndarray:
    v = vals.astype(np.uint8)
    return ((v & 1) | ((v >> 1) << (drop_bits + 1))).astype(np.uint8)


def pack_bits(vals: np.ndarray, kb: int) -> np.ndarray:
    """Pack kb-bit values into an LSB-first bitstream."""
    bits = ((vals.astype(np.uint8)[:, None] >> np.arange(kb, dtype=np.uint8)) & 1).astype(np.uint8)
    return np.packbits(bits.reshape(-1), bitorder="little")


def unpack_bits(packed: np.ndarray, kb: int, count: int) -> np.ndarray:
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), bitorder="little")[: count * kb]
    bits = bits.reshape(count, kb).astype(np.uint8)
    return (bits << np.arange(kb, dtype=np.uint8)).sum(axis=1, dtype=np.uint32).astype(np.uint8)


# =================================================================================================
# Original WarpGate v7.1 CPU / edge plane coder (unchanged reference)
# =================================================================================================

class WarpGateV7_1Engine:
    """
    WarpGate v7.1 GPU-Native Plane Router & Error-Bounded Quantizer:
      - Mode 0x00: Raw plane (incompressible random mantissa)
      - Mode 0x01: Constant / Sub-byte Bitpack (0..7 bits/val, zero bitmask -> WG-EB mantissas)
      - Mode 0x02: Direct Top-15 Nibble-LUT + 0xF Escape (zero bitmask -> BF16/FP32 exponents)
      - Mode 0x03: 32-lane Warp Gate 1/2 + uint32 warp masks + Nibble-LUT (smooth telemetry)
    """

    @staticmethod
    def quantize_eb_mantissa(raw: bytes, stride: int, drop_bits: int) -> bytes:
        """Keeps Sign + Exponent 100% lossless; truncates bottom `drop_bits` of mantissa."""
        if drop_bits <= 0 or stride not in (2, 4):
            return raw
        n = len(raw)
        aligned = (n // stride) * stride
        out = bytearray(raw)
        if stride == 2:
            mask = (0xFF << min(7, drop_bits)) & 0xFF
            for i in range(0, aligned, 2):
                out[i] &= mask
        elif stride == 4:
            clear_mask = (1 << min(23, drop_bits)) - 1
            keep_mask = (~clear_mask) & 0xFFFFFFFF
            for i in range(0, aligned, 4):
                w = out[i] | (out[i + 1] << 8) | (out[i + 2] << 16) | (out[i + 3] << 24)
                w &= keep_mask
                out[i], out[i + 1], out[i + 2], out[i + 3] = (
                    w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, (w >> 24) & 0xFF
                )
        return bytes(out)

    @staticmethod
    def _encode_plane_gpu_native(pl: bytearray) -> bytes:
        n = len(pl)
        best = bytes([0x00]) + bytes(pl)

        min_v = min(pl)
        max_v = max(pl)
        span = max_v - min_v
        if span == 0:
            return bytes([0x01, 0, min_v])
        bw = span.bit_length()
        if bw < 8:
            acc = 0
            for v in pl:
                acc = (acc << bw) | (v - min_v)
            total_bits = n * bw
            blen = (total_bits + 7) // 8
            acc <<= (blen * 8) - total_bits
            cand_bp = bytes([0x01, bw, min_v]) + acc.to_bytes(blen, "big")
            if len(cand_bp) < len(best):
                best = cand_bp

        freqs = Counter(pl)
        top15 = [sym for sym, _ in freqs.most_common(15)]
        while len(top15) < 15:
            top15.append(0)
        lut = {sym: idx for idx, sym in enumerate(top15)}
        nibs = []
        for v in pl:
            idx = lut.get(v)
            if idx is not None:
                nibs.append(idx)
            else:
                nibs.extend((0x0F, (v >> 4) & 0x0F, v & 0x0F))
        nib_bytes = bytearray((len(nibs) + 1) // 2)
        for ni, nv in enumerate(nibs):
            nib_bytes[ni >> 1] |= (nv << 4) if (ni & 1) == 0 else nv
        cand_nib = bytes([0x02]) + bytes(top15) + bytes(nib_bytes)
        if len(cand_nib) < len(best):
            best = cand_nib

        num_warps = (n + 31) // 32
        masks = bytearray(num_warps * 4)
        clues = bytearray()
        for w in range(num_warps):
            ws = w * 32
            we = min(n, ws + 32)
            m32 = 0
            for lane in range(we - ws):
                idx = ws + lane
                val = pl[idx]
                pred = None
                if lane >= 2 and pl[idx - 1] == pl[idx - 2]:
                    pred = pl[idx - 1]
                elif lane >= 3:
                    d1 = (pl[idx - 1] - pl[idx - 2]) & 0xFF
                    d2 = (pl[idx - 2] - pl[idx - 3]) & 0xFF
                    if d1 == d2:
                        pred = (pl[idx - 1] + d1) & 0xFF
                if pred is None or pred != val:
                    m32 |= 1 << lane
                    clues.append(val)
            struct.pack_into("<I", masks, w * 4, m32)

        if len(clues) < int(n * 0.70):
            cfreqs = Counter(clues)
            ctop15 = [sym for sym, _ in cfreqs.most_common(15)]
            while len(ctop15) < 15:
                ctop15.append(0)
            clut = {sym: idx for idx, sym in enumerate(ctop15)}
            cnibs = []
            for c in clues:
                idx = clut.get(c)
                if idx is not None:
                    cnibs.append(idx)
                else:
                    cnibs.extend((0x0F, (c >> 4) & 0x0F, c & 0x0F))
            cnib_bytes = bytearray((len(cnibs) + 1) // 2)
            for ni, nv in enumerate(cnibs):
                cnib_bytes[ni >> 1] |= (nv << 4) if (ni & 1) == 0 else nv
            cand_warp = bytes([0x03]) + bytes(ctop15) + bytes(masks) + bytes(cnib_bytes)
            if len(cand_warp) < len(best):
                best = cand_warp

        return best

    def compress_stream_gpu_profile(self, data: bytes, stride: int) -> bytes:
        n = len(data)
        aligned = (n // stride) * stride
        best_overall = None

        for sign_rot in ((False, True) if stride in (2, 4) else (False,)):
            rot = bytearray(data)
            if sign_rot and stride == 2:
                for i in range(0, aligned, 2):
                    v = rot[i] | (rot[i + 1] << 8)
                    v = ((v << 1) | (v >> 15)) & 0xFFFF
                    rot[i], rot[i + 1] = v & 0xFF, (v >> 8) & 0xFF
            elif sign_rot and stride == 4:
                for i in range(0, aligned, 4):
                    v = rot[i] | (rot[i + 1] << 8) | (rot[i + 2] << 16) | (rot[i + 3] << 24)
                    v = ((v << 1) | (v >> 31)) & 0xFFFFFFFF
                    rot[i], rot[i + 1], rot[i + 2], rot[i + 3] = (
                        v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF
                    )

            chunks = aligned // stride
            planes = [bytearray(chunks) for _ in range(stride)]
            for c in range(chunks):
                base = c * stride
                for s in range(stride):
                    planes[s][c] = rot[base + s]

            out = bytearray(struct.pack("<IBB", n, stride, 1 if sign_rot else 0))
            for p_id in range(stride):
                pl_raw = planes[p_id]
                enc_raw = self._encode_plane_gpu_native(pl_raw)

                pl_xor = bytearray(pl_raw)
                for i in range(chunks - 1, 0, -1):
                    if (i & 31) != 0:
                        pl_xor[i] ^= pl_xor[i - 1]
                enc_xor = self._encode_plane_gpu_native(pl_xor)

                if len(enc_xor) < len(enc_raw):
                    out.append(0x01)
                    out.extend(enc_xor)
                else:
                    out.append(0x00)
                    out.extend(enc_raw)

            if best_overall is None or len(out) < len(best_overall):
                best_overall = bytes(out)

        return best_overall


__all__ = [
    "layout", "parse_header", "encode_bf16", "decode_bf16", "build_exp_lut",
    "eb_quantize_bf16", "eb_squeeze_mantissa", "eb_expand_mantissa", "pack_bits", "unpack_bits",
    "WarpGateV7_1Engine",
]
