# SPDX-License-Identifier: Apache-2.0
"""L9.551 (owner 2026-12-15: "we will also need cryptomatte of the segmentation + matting for individual control of
each element"): encode per-object mattes as a Cryptomatte, readable by Nuke's Cryptomatte gizmo and any
spec-following decoder.

Clean-room implementation of the public Cryptomatte specification v1.2 (Psyop, BSD-3-Clause; the spec text, not
code, was read 2026-12-15: github.com/Psyop/Cryptomatte/specification/cryptomatte_specification.pdf):

- channels ``{type}00.R/G/B/A``, ``{type}01...``: R = ID rank 2k, G = its coverage, B = ID rank 2k+1, A = its
  coverage; ranks ordered by coverage, highest first; an empty sample has ID 0 (and coverage 0);
- ID = MurmurHash3_x86_32(UTF-8 name, seed 0); if its exponent bits are all 0 or all 1, bit 23 is toggled; the 32
  bits are read as a little-endian float32 ("uint32_to_float32");
- header ``cryptomatte/<key>/name|hash|conversion|manifest``, key = the first 7 hex digits of the type name's ID,
  manifest = JSON {name: 8-digit hex of the float's bits}.

No dependency: the 32-bit MurmurHash3 is written out below (checked against the spec's examples). Writing the EXR
needs OpenImageIO (optional; ``write_exr`` says so in words when it is missing).
"""
from __future__ import annotations

import json
import struct
from typing import Dict, List, Sequence, Tuple

import numpy as np

HASH = "MurmurHash3_32"
CONVERSION = "uint32_to_float32"
DEFAULT_LEVELS = 6                      # the spec's suggested default: 3 numbered layers (00, 01, 02)


def murmur3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3_x86_32, unsigned result."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & 0xFFFFFFFF
    n = len(data)
    nblocks = n // 4
    for i in range(nblocks):
        k = int.from_bytes(data[4 * i:4 * i + 4], "little")
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[4 * nblocks:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= n
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def _bits(name: str) -> int:
    h = murmur3_32(str(name).encode("utf-8"), 0)
    if (h >> 23 & 255) in (0, 255):
        h ^= 1 << 23
    return h


def name_to_id(name: str) -> float:
    """The float32 ID of a name (as Python float, exactly representable in float32)."""
    return struct.unpack("<f", struct.pack("<I", _bits(name)))[0]


def id_hex(name: str) -> str:
    return f"{_bits(name):08x}"


def layer_key(type_name: str) -> str:
    return id_hex(type_name)[:7]


def manifest(names: Sequence[str]) -> Dict[str, str]:
    return {str(n): id_hex(str(n)) for n in names}


def unique_names(names: Sequence[str]) -> List[str]:
    """Object names made unique (equal names would share one ID, which the spec allows but hides objects)."""
    base = [str(n or "").strip() or f"object{i + 1}" for i, n in enumerate(names)]
    used, out = set(), []
    for n in base:
        if n in used:                                      # suffix until free of every name given or made so far
            k = 2
            while f"{n}_{k}" in used or f"{n}_{k}" in base:
                k += 1
            n = f"{n}_{k}"
        used.add(n)
        out.append(n)
    return out


def encode(alphas: np.ndarray, names: Sequence[str], levels: int = DEFAULT_LEVELS) -> np.ndarray:
    """alphas [N, H, W] in 0..1 (one per object) -> [H, W, 2 * ceil(levels / 2) * 2] float32 channels in the order
    {type}00.R, .G, .B, .A, {type}01.R, ... (ID, coverage, ID, coverage, ...). Where objects overlap and their
    alphas sum above 1 they are scaled to sum to 1 (coverage is a share of the pixel)."""
    a = np.clip(np.asarray(alphas, np.float32), 0.0, 1.0)
    if a.ndim != 3 or a.shape[0] != len(names):
        raise ValueError(f"cryptomatte: {a.shape[0] if a.ndim == 3 else '?'} mattes for {len(names)} names.")
    n_obj, H, W = a.shape
    levels = max(2, int(levels) + (int(levels) & 1))
    total = a.sum(0)
    over = total > 1.0
    if over.any():
        a = a.copy()
        a[:, over] /= total[over]
    ids = np.array([name_to_id(n) for n in names], np.float32)
    k = min(levels, n_obj)
    order = np.argsort(-a, axis=0, kind="stable")[:k]                                   # [k, H, W]
    cov = np.take_along_axis(a, order, axis=0)
    rid = ids[order]
    rid[cov <= 0] = 0.0
    cov[cov <= 0] = 0.0
    out = np.zeros((H, W, levels * 2), np.float32)
    out[..., 0:2 * k:2] = np.moveaxis(rid, 0, -1)
    out[..., 1:2 * k:2] = np.moveaxis(cov, 0, -1)
    return out


def channel_names(type_name: str, levels: int = DEFAULT_LEVELS) -> List[str]:
    levels = max(2, int(levels) + (int(levels) & 1))
    return [f"{type_name}{i:02d}.{c}" for i in range(levels // 2) for c in "RGBA"]


def header(type_name: str, names: Sequence[str]) -> Dict[str, str]:
    key = layer_key(type_name)
    return {f"cryptomatte/{key}/name": type_name, f"cryptomatte/{key}/hash": HASH,
            f"cryptomatte/{key}/conversion": CONVERSION,
            f"cryptomatte/{key}/manifest": json.dumps(manifest(names), separators=(",", ":"))}


def decode(channels: np.ndarray, name: str) -> np.ndarray:
    """One name's matte back out of encoded channels (what a Cryptomatte keyer does)."""
    i = np.float32(name_to_id(name))
    c = np.asarray(channels, np.float32)
    return ((c[..., 0::2] == i) * c[..., 1::2]).sum(-1)


def write_exr(path: str, alphas: np.ndarray, names: Sequence[str], rgb: np.ndarray = None,
              type_name: str = "CryptoObject", levels: int = DEFAULT_LEVELS) -> Tuple[str, Dict[str, str]]:
    """One frame as an EXR: optional R, G, B (the plate) + the Cryptomatte layers + header. Returns (path, manifest)."""
    try:
        import OpenImageIO as oiio  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        raise RuntimeError("Writing a Cryptomatte EXR needs OpenImageIO (pip install OpenImageIO).") from None
    names = unique_names(names)
    enc = encode(alphas, names, levels)
    H, W = enc.shape[:2]
    chans = channel_names(type_name, levels)
    data = enc
    if rgb is not None:
        rgb = np.asarray(rgb, np.float32)[..., :3]
        if rgb.shape[:2] != (H, W):
            raise ValueError("cryptomatte: the plate and the mattes differ in size.")
        data = np.concatenate([rgb, enc], -1)
        chans = ["R", "G", "B"] + chans
    spec = oiio.ImageSpec(W, H, len(chans), oiio.FLOAT)
    spec.channelnames = tuple(chans)
    spec.attribute("compression", "zip")
    for k, v in header(type_name, names).items():
        spec.attribute(k, v)
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"cryptomatte: cannot create {path}: {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"cryptomatte: cannot open {path}: {out.geterror()}")
        if not out.write_image(np.ascontiguousarray(data)):
            raise RuntimeError(f"cryptomatte: cannot write {path}: {out.geterror()}")
    finally:
        out.close()
    return path, manifest(names)
