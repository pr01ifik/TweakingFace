"""Model merging, streaming tensor by tensor over safetensors shards.

Methods: linear, slerp, task_arithmetic, ties, dare_ties.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..utils import modelio

SHARD_BYTES = 4 * 1024 ** 3


# ---------------------------------------------------------------- math (pure)

def slerp(t: float, v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a, b = v0.flatten(), v1.flatten()
    na, nb = a.norm(), b.norm()
    if na < eps or nb < eps:
        return torch.lerp(v0, v1, t)
    dot = torch.clamp((a / na) @ (b / nb), -1.0, 1.0)
    if dot.abs() > 0.9995:
        return torch.lerp(v0, v1, t)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    res = (torch.sin((1 - t) * omega) / so) * v0 + (torch.sin(t * omega) / so) * v1
    return res


def _trim_topk(delta: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0 or delta.numel() == 0:
        return delta
    k = max(1, int(delta.numel() * density))
    flat = delta.abs().flatten()
    if k >= flat.numel():
        return delta
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))


def _dare(delta: torch.Tensor, density: float, gen: torch.Generator) -> torch.Tensor:
    if density >= 1.0:
        return delta
    mask = (torch.rand(delta.shape, generator=gen) < density).to(delta.dtype)
    return delta * mask / density


def merge_tensors(method: str, tensors: List[torch.Tensor], weights: List[float],
                  base: Optional[torch.Tensor] = None, t: float = 0.5, density: float = 0.5,
                  seed: int = 0) -> torch.Tensor:
    """Merge same-shape float32 tensors. Returns float32."""
    ts = [x.float() for x in tensors]
    w = [float(x) for x in weights]
    if method == "linear":
        tot = sum(w) or 1.0
        out = sum(wi * x for wi, x in zip(w, ts)) / tot
        return out
    if method == "slerp":
        if len(ts) != 2:
            raise ValueError("slerp requires exactly 2 models")
        return slerp(t, ts[0], ts[1])
    if base is None:
        raise ValueError(f"'{method}' requires a base model")
    b = base.float()
    deltas = [x - b for x in ts]
    if method == "task_arithmetic":
        return b + sum(wi * d for wi, d in zip(w, deltas))
    if method in ("ties", "dare_ties"):
        if method == "ties":
            deltas = [_trim_topk(d, density) for d in deltas]
        else:
            gen = torch.Generator().manual_seed(seed)
            deltas = [_dare(d, density, gen) for d in deltas]
        wd = [wi * d for wi, d in zip(w, deltas)]
        stacked = torch.stack(wd)
        sign = torch.sign(stacked.sum(0))
        agree = (torch.sign(stacked) == sign.unsqueeze(0)) & (stacked != 0)
        num = (stacked * agree).sum(0)
        wt = torch.stack([torch.full_like(b, wi) for wi in w])
        den = (wt * agree).sum(0)
        merged = num / den.clamp_min(1e-8)
        # num already includes weights; dividing by sum of agreeing weights normalizes
        return b + merged
    raise ValueError(f"Unknown merge method: {method}")


# ---------------------------------------------------------------- streaming

class _Shards:
    def __init__(self, model_dir: str):
        self.dir = Path(model_dir)
        self.wm = modelio.weight_map(model_dir)
        self._open: Dict[str, Any] = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.wm[name]
        if shard not in self._open:
            self._open[shard] = safe_open(str(self.dir / shard), "pt")
        return self._open[shard].get_tensor(name)

    def shape(self, name: str):
        shard = self.wm[name]
        with safe_open(str(self.dir / shard), "pt") as f:
            return tuple(f.get_slice(name).get_shape()), f.get_slice(name).get_dtype()

    def close(self):
        self._open.clear()


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    method = p["method"]
    entries = p["models"]
    if not isinstance(entries, list) or len(entries) < (2 if method != "task_arithmetic" else 1):
        raise ValueError("Provide at least 2 models to merge.")
    infos = [modelio.require_editable(e["model_id"], ctx) for e in entries]
    weights = [float(e.get("weight", 1.0)) for e in entries]
    base_info = modelio.require_editable(p["base_model_id"], ctx) if p.get("base_model_id") else None
    if method in ("task_arithmetic", "ties", "dare_ties") and base_info is None:
        raise ValueError(f"Method '{method}' requires base_model_id.")
    if method == "slerp" and len(entries) != 2:
        raise ValueError("slerp requires exactly 2 models.")
    t, density = float(p.get("t", 0.5)), float(p.get("density", 0.5))

    all_infos = infos + ([base_info] if base_info else [])
    ref_cfg = modelio.load_config(all_infos[0]["path"])
    for mi in all_infos[1:]:
        c = modelio.load_config(mi["path"])
        if c.get("architectures") != ref_cfg.get("architectures"):
            raise ValueError(f"Architecture mismatch: {mi['name']} is {c.get('architectures')} but "
                             f"{all_infos[0]['name']} is {ref_cfg.get('architectures')}")

    srcs = [_Shards(i["path"]) for i in infos]
    base_src = _Shards(base_info["path"]) if base_info else None
    names = list(srcs[0].wm.keys())
    # verify names and shapes
    ctx.progress(0.01, "Checking compatibility")
    for s, i in zip(srcs[1:] + ([base_src] if base_src else []), infos[1:] + ([base_info] if base_info else [])):
        missing = set(names) - set(s.wm.keys())
        if missing:
            raise ValueError(f"Model '{i['name']}' lacks tensors present in the first model, e.g. {sorted(missing)[:3]}")
    for n in names:
        shp0, _ = srcs[0].shape(n)
        for s, i in zip(srcs[1:] + ([base_src] if base_src else []), infos[1:] + ([base_info] if base_info else [])):
            shp, _ = s.shape(n)
            if shp != shp0:
                raise ValueError(f"Shape mismatch for '{n}': {shp0} vs {shp} in '{i['name']}'")
    ctx.check_cancel()

    out = modelio.prepare_output(p["output_name"])
    new_map: Dict[str, str] = {}
    shard_idx, cur, cur_bytes, total = 0, {}, 0, 0
    pending_shards: List[str] = []

    def flush():
        nonlocal shard_idx, cur, cur_bytes
        if not cur:
            return
        fname = f"model-{shard_idx + 1:05d}.safetensors"
        save_file(cur, str(out / fname), metadata={"format": "pt"})
        for k in cur:
            new_map[k] = fname
        pending_shards.append(fname)
        shard_idx += 1
        cur, cur_bytes = {}, 0

    for i, name in enumerate(names):
        ctx.check_cancel()
        ts = [s.get(name) for s in srcs]
        dtype = ts[0].dtype
        if not dtype.is_floating_point:
            merged = ts[0]
        else:
            b = base_src.get(name) if base_src else None
            merged = merge_tensors(method, ts, weights, b, t, density, seed=i).to(dtype)
        cur[name] = merged.contiguous()
        sz = merged.numel() * merged.element_size()
        cur_bytes += sz
        total += sz
        if cur_bytes >= SHARD_BYTES:
            flush()
        ctx.progress(0.05 + 0.9 * (i + 1) / len(names), f"Merging tensors ({i + 1}/{len(names)})")
        del ts
    flush()
    for s in srcs + ([base_src] if base_src else []):
        s.close()

    # rename shards to final "-of-N" names
    n_sh = len(pending_shards)
    if n_sh == 1:
        (out / pending_shards[0]).rename(out / "model.safetensors")
    else:
        rename = {}
        for j, f in enumerate(pending_shards):
            nf = f"model-{j + 1:05d}-of-{n_sh:05d}.safetensors"
            (out / f).rename(out / nf)
            rename[f] = nf
        new_map = {k: rename[v] for k, v in new_map.items()}
        modelio.write_index(out, new_map, total)

    donor = base_info or infos[0]
    modelio.copy_side_files(donor["path"], out)
    body = (
        "## Modification: model merge\n\n"
        f"- Method: `{method}`" + (f" (t={t})" if method == "slerp" else "") +
        (f", density={density}" if method in ("ties", "dare_ties") else "") + "\n"
        + (f"- Base: `{base_info['name']}`\n" if base_info else "")
        + "- Models:\n" + "\n".join(f"  - `{i['name']}` (weight {w})" for i, w in zip(infos, weights)))
    modelio.write_model_card(out, out.name, donor["name"], body, ["merge"])
    return {"output_path": str(out), "tensors": len(names), "shards": n_sh}
