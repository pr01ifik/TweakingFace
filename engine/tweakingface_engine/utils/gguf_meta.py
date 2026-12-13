"""Minimal GGUF metadata reader (header only; never loads tensors)."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, Optional

_FT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
       10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
       16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 30: "IQ4_NL",
       32: "BF16"}

_SIZES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}


def _read_value(f, t: int, depth: int = 0) -> Any:
    if t in _SIZES:
        fmt = _SIZES[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if depth > 0 or n > 4096:
            # skip big arrays (tokenizer vocab) without keeping them
            for _ in range(n):
                _read_value(f, et, depth + 1)
            return None
        return [_read_value(f, et, depth + 1) for _ in range(n)]
    raise ValueError(f"bad gguf type {t}")


def read_metadata(path: str | Path, stop_at_tokenizer: bool = True) -> Dict[str, Any]:
    """Return KV metadata of a GGUF file ({} on any failure)."""
    meta: Dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            (version,) = struct.unpack("<I", f.read(4))
            if version < 2:
                return {}
            _tensors, n_kv = struct.unpack("<QQ", f.read(16))
            for _ in range(min(n_kv, 5000)):
                (kl,) = struct.unpack("<Q", f.read(8))
                key = f.read(kl).decode("utf-8", "replace")
                (t,) = struct.unpack("<I", f.read(4))
                if stop_at_tokenizer and key.startswith("tokenizer."):
                    break
                val = _read_value(f, t)
                if val is not None:
                    meta[key] = val
    except Exception:
        return meta
    return meta


def describe(meta: Dict[str, Any]) -> Dict[str, Optional[str]]:
    arch = meta.get("general.architecture")
    ft = meta.get("general.file_type")
    return {
        "architecture": arch,
        "quantization": _FT.get(ft) if isinstance(ft, int) else None,
        "parameters": meta.get("general.size_label"),
        "name": meta.get("general.name"),
    }


def source_candidates(meta: Dict[str, Any], fallback_name: str = "") -> list[str]:
    out: list[str] = []
    i = 0
    while f"general.base_model.{i}.repo_url" in meta or f"general.base_model.{i}.name" in meta:
        url = meta.get(f"general.base_model.{i}.repo_url")
        if url and "huggingface.co/" in url:
            out.append(url.split("huggingface.co/")[1].strip("/"))
        else:
            nm = meta.get(f"general.base_model.{i}.name")
            org = meta.get(f"general.base_model.{i}.organization")
            if nm and org:
                out.append(f"{org}/{nm.replace(' ', '-')}")
            elif nm:
                out.append(nm.replace(" ", "-"))
        i += 1
    name = meta.get("general.name")
    org = meta.get("general.organization") or meta.get("general.author")
    if name:
        if org:
            out.append(f"{org}/{str(name).replace(' ', '-')}")
        out.append(str(name).replace(" ", "-"))
    if fallback_name:
        out.append(fallback_name)
    seen, res = set(), []
    for c in out:
        if c and c not in seen:
            seen.add(c)
            res.append(c)
    return res
