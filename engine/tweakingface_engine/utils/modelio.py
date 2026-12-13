"""Helpers for reading/writing HF-style model directories."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .. import settings

SIDE_FILES = [
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json",
    "chat_template.jinja", "chat_template.json", "preprocessor_config.json",
    "config.json",
]


class JobCancelled(Exception):
    pass


def safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    if not n:
        raise ValueError("output_name is empty or invalid")
    return n


def prepare_output(output_name: str) -> Path:
    out = settings.output_dir() / safe_name(output_name)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output folder already exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_config(model_dir: str | Path) -> dict:
    p = Path(model_dir) / "config.json"
    if not p.exists():
        raise ValueError(f"No config.json in {model_dir}")
    return json.loads(p.read_text())


def copy_side_files(src: str | Path, dst: str | Path, skip: Tuple[str, ...] = ()) -> None:
    src, dst = Path(src), Path(dst)
    for n in SIDE_FILES:
        if n in skip:
            continue
        f = src / n
        if f.exists():
            shutil.copy2(f, dst / n)


def weight_files(model_dir: str | Path) -> List[Path]:
    return sorted(Path(model_dir).glob("*.safetensors"))


def weight_map(model_dir: str | Path) -> Dict[str, str]:
    """tensor name -> shard filename."""
    d = Path(model_dir)
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return dict(json.loads(idx.read_text())["weight_map"])
    from safetensors import safe_open
    m: Dict[str, str] = {}
    for f in weight_files(d):
        with safe_open(str(f), "numpy") as sf:  # numpy handles keys only here
            for k in sf.keys():
                m[k] = f.name
    return m


def write_index(out: Path, weight_map_: Dict[str, str], total_size: int) -> None:
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map_}, indent=2))


def resolve_model(model_id: str):
    """Return the discovery Model for an id or raise ValueError."""
    from .. import discovery
    m = discovery.get_model(model_id)
    if m is None:
        raise ValueError(f"Unknown model id: {model_id}")
    return m


def require_editable(model_id: str, ctx=None):
    """Return an editable Model. With `ctx`, a convertible (GGUF / quantized MLX) model is dequantized
    into the cache first and the returned dict points at the full-precision copy."""
    m = resolve_model(model_id)
    if not m["editable"] and ctx is not None and m.get("convertible"):
        from . import dequant
        return dequant.ensure_dequantized(ctx, m)
    if not m["editable"]:
        raise ValueError(
            f"Model '{m['name']}' ({m['format']}) is not editable: {m.get('notes') or 'weights are not modifiable'}")
    return m


def device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def torch_dtype(name: str):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(name, torch.bfloat16)


def write_model_card(out: Path, title: str, base: str, body: str, tags: Optional[list] = None) -> None:
    tags = tags or []
    tag_s = "\n".join(f"- {t}" for t in ["tweakingface"] + tags)
    (out / "README.md").write_text(
        f"---\ntags:\n{tag_s}\nbase_model: {base}\n---\n\n# {title}\n\n"
        f"Created with TweakingFace from `{base}`.\n\n{body}\n")
