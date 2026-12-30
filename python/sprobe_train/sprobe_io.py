"""Binary reader/writer for .sprobe v1 artifacts (byte-exact match to include/sprobe/format.hpp)."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"SPRB"
FORMAT_VERSION = 1
HEADER_BYTES = 256

# Exact packed little-endian struct matching SprobeHeaderV1 in include/sprobe/format.hpp
HEADER_STRUCT = struct.Struct(
    "<"
    "4s"    # magic[4]
    "I"     # version
    "I"     # flags
    "I"     # d_model
    "I"     # n_layers
    "I"     # hook_layer
    "I"     # rank_r
    "B"     # default_agg
    "B"     # default_fusion
    "H"     # default_topk
    "H"     # skip_sink_tokens
    "H"     # reserved_u16
    "32s"   # hook_tensor_name[32]
    "32s"   # arch_name[32]
    "16s"   # weight_quant_tag[16]
    "8s"    # kv_quant_tag[8]
    "f"     # b_lin
    "f"     # inv_sigma_perp2
    "f"     # recal_scale
    "f"     # eps_norm
    "7f"    # fusion_params[7]
    "3f"    # thresholds[3]
    "2f"    # ood_thresholds[2]
    "3f"    # dual_fuse_weights[3]
    "I"     # payload_crc32
    "I"     # payload_bytes
    "I"     # json_footer_offset
    "I"     # json_footer_len
    "40s"   # reserved[40]
)

assert HEADER_STRUCT.size == HEADER_BYTES, f"Header size {HEADER_STRUCT.size} != {HEADER_BYTES}"


class HeaderFlags(IntFlag):
    L2_NORM_LINEAR = 1 << 0
    HAS_MAHALANOBIS = 1 << 1
    HAS_RECAL_SHIFT = 1 << 2
    HAS_DIAG_SCALE = 1 << 3
    U_IS_FP16 = 1 << 4


class AggMode(IntEnum):
    LAST_TOKEN = 0
    TOPK_MEAN = 1
    DUAL_FUSE = 2


class FusionMode(IntEnum):
    LINEAR_ONLY = 0
    MAHALANOBIS_ONLY = 1
    LOG_LINEAR_HYBRID = 2
    DISJUNCTIVE_OR = 3


def _pack_str(s: str, n: int) -> bytes:
    b = s.encode("utf-8")[: n - 1]
    return b + b"\x00" * (n - len(b))


def _unpack_str(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


@dataclass
class SprobeArtifact:
    d_model: int
    n_layers: int
    hook_layer: int
    w_lin: np.ndarray               # (d,) float32
    mu_ben: np.ndarray              # (d,) float32
    b_lin: float = 0.0
    rank_r: int = 0
    woodbury_coef: np.ndarray | None = None  # (r,) float32
    U: np.ndarray | None = None              # (r, d) float16 or float32
    inv_sigma_perp2: float = 1.0
    delta_mu_q: np.ndarray | None = None     # (d,) float32
    inv_std: np.ndarray | None = None        # (d,) float32
    recal_scale: float = 1.0
    eps_norm: float = 1e-6
    use_l2_norm: bool = True
    u_is_fp16: bool = True
    default_agg: AggMode = AggMode.LAST_TOKEN
    default_fusion: FusionMode = FusionMode.LOG_LINEAR_HYBRID
    default_topk: int = 8
    skip_sink_tokens: int = 4
    hook_tensor_name: str = ""
    arch_name: str = "llama"
    weight_quant_tag: str = "F16"
    kv_quant_tag: str = "f16"
    fusion_params: tuple[float, ...] = (1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
    thresholds: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ood_thresholds: tuple[float, float] = (0.0, 0.0)
    dual_fuse_weights: tuple[float, float, float] = (0.5, 0.5, 0.0)
    metadata: dict[str, Any] = field(default_factory=dict)


def save_sprobe(path: str | Path, art: SprobeArtifact) -> None:
    d = int(art.d_model)
    w_lin = np.ascontiguousarray(art.w_lin, dtype="<f4")
    mu_ben = np.ascontiguousarray(art.mu_ben, dtype="<f4")
    if w_lin.shape != (d,) or mu_ben.shape != (d,):
        raise ValueError(f"Expected w_lin/mu_ben shape ({d},), got {w_lin.shape}/{mu_ben.shape}")

    flags = HeaderFlags(0)
    if art.use_l2_norm:
        flags |= HeaderFlags.L2_NORM_LINEAR

    chunks: list[bytes] = [w_lin.tobytes(), mu_ben.tobytes()]

    if art.delta_mu_q is not None:
        dm = np.ascontiguousarray(art.delta_mu_q, dtype="<f4")
        if dm.shape != (d,):
            raise ValueError("delta_mu_q shape mismatch")
        flags |= HeaderFlags.HAS_RECAL_SHIFT
        chunks.append(dm.tobytes())

    if art.inv_std is not None:
        inv_s = np.ascontiguousarray(art.inv_std, dtype="<f4")
        if inv_s.shape != (d,):
            raise ValueError("inv_std shape mismatch")
        flags |= HeaderFlags.HAS_DIAG_SCALE
        chunks.append(inv_s.tobytes())

    r = int(art.rank_r)
    if r > 0 and art.U is not None and art.woodbury_coef is not None:
        flags |= HeaderFlags.HAS_MAHALANOBIS
        coef = np.ascontiguousarray(art.woodbury_coef, dtype="<f4")
        if coef.shape != (r,):
            raise ValueError("woodbury_coef shape mismatch")
        chunks.append(coef.tobytes())
        if art.u_is_fp16:
            flags |= HeaderFlags.U_IS_FP16
            u_arr = np.ascontiguousarray(art.U, dtype="<f2")
        else:
            u_arr = np.ascontiguousarray(art.U, dtype="<f4")
        if u_arr.shape != (r, d):
            raise ValueError(f"U shape mismatch: expected ({r}, {d}), got {u_arr.shape}")
        chunks.append(u_arr.tobytes())
    else:
        r = 0

    payload = b"".join(chunks)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    footer_bytes = json.dumps(art.metadata, sort_keys=True).encode("utf-8") if art.metadata else b""
    hook_name = art.hook_tensor_name or f"l_out-{art.hook_layer}"

    header = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        int(flags),
        d,
        int(art.n_layers),
        int(art.hook_layer),
        r,
        int(art.default_agg),
        int(art.default_fusion),
        int(art.default_topk),
        int(art.skip_sink_tokens),
        0,
        _pack_str(hook_name, 32),
        _pack_str(art.arch_name, 32),
        _pack_str(art.weight_quant_tag, 16),
        _pack_str(art.kv_quant_tag, 8),
        float(art.b_lin),
        float(art.inv_sigma_perp2),
        float(art.recal_scale),
        float(art.eps_norm),
        *[float(x) for x in art.fusion_params],
        *[float(x) for x in art.thresholds],
        *[float(x) for x in art.ood_thresholds],
        *[float(x) for x in art.dual_fuse_weights],
        crc,
        len(payload),
        HEADER_BYTES + len(payload),
        len(footer_bytes),
        b"\x00" * 40,
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(payload)
        if footer_bytes:
            f.write(footer_bytes)


def load_sprobe(path: str | Path) -> SprobeArtifact:
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_BYTES:
        raise ValueError("File smaller than 256-byte .sprobe header")

    fields = HEADER_STRUCT.unpack_from(raw, 0)
    magic, ver, flags_int, d, n_layers, hook_layer, r = fields[0:7]
    if magic != MAGIC or ver != FORMAT_VERSION:
        raise ValueError(f"Invalid .sprobe header: magic={magic!r}, version={ver}")
    flags = HeaderFlags(flags_int)

    payload_crc = fields[35]
    payload_bytes = fields[36]
    footer_off = fields[37]
    footer_len = fields[38]

    payload = raw[HEADER_BYTES : HEADER_BYTES + payload_bytes]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != payload_crc:
        raise ValueError("CRC32 mismatch in .sprobe payload")

    cur = 0

    def take(count: int, dtype: str) -> np.ndarray:
        nonlocal cur
        itemsize = np.dtype(dtype).itemsize
        nbytes = count * itemsize
        arr = np.frombuffer(payload, dtype=dtype, count=count, offset=cur).copy()
        cur += nbytes
        return arr

    w_lin = take(d, "<f4")
    mu_ben = take(d, "<f4")
    delta_mu_q = take(d, "<f4") if (flags & HeaderFlags.HAS_RECAL_SHIFT) else None
    inv_std = take(d, "<f4") if (flags & HeaderFlags.HAS_DIAG_SCALE) else None
    woodbury_coef = None
    U = None
    if (flags & HeaderFlags.HAS_MAHALANOBIS) and r > 0:
        woodbury_coef = take(r, "<f4")
        u_dtype = "<f2" if (flags & HeaderFlags.U_IS_FP16) else "<f4"
        U = take(r * d, u_dtype).reshape(r, d)

    meta: dict[str, Any] = {}
    if footer_len > 0:
        meta = json.loads(raw[footer_off : footer_off + footer_len].decode("utf-8"))

    return SprobeArtifact(
        d_model=d,
        n_layers=n_layers,
        hook_layer=hook_layer,
        w_lin=w_lin,
        mu_ben=mu_ben,
        b_lin=fields[16],
        rank_r=r,
        woodbury_coef=woodbury_coef,
        U=U,
        inv_sigma_perp2=fields[17],
        delta_mu_q=delta_mu_q,
        inv_std=inv_std,
        recal_scale=fields[18],
        eps_norm=fields[19],
        use_l2_norm=bool(flags & HeaderFlags.L2_NORM_LINEAR),
        u_is_fp16=bool(flags & HeaderFlags.U_IS_FP16),
        default_agg=AggMode(fields[7]),
        default_fusion=FusionMode(fields[8]),
        default_topk=fields[9],
        skip_sink_tokens=fields[10],
        hook_tensor_name=_unpack_str(fields[12]),
        arch_name=_unpack_str(fields[13]),
        weight_quant_tag=_unpack_str(fields[14]),
        kv_quant_tag=_unpack_str(fields[15]),
        fusion_params=tuple(fields[20:27]),
        thresholds=tuple(fields[27:30]),
        ood_thresholds=tuple(fields[30:32]),
        dual_fuse_weights=tuple(fields[32:35]),
        metadata=meta,
    )
