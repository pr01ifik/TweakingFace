"""Load prompts / records from local files or HF datasets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import settings


def read_local_records(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"text": l.strip()} for l in path.read_text(errors="replace").splitlines() if l.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = data.get("data") or data.get("train") or list(data.values())[0]
        return [r if isinstance(r, dict) else {"text": str(r)} for r in data]
    recs = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            r = {"text": line}
        recs.append(r if isinstance(r, dict) else {"text": str(r)})
    return recs


def load_records(spec: str, limit: Optional[int] = None, split: str = "train") -> List[Dict[str, Any]]:
    """spec = local .txt/.json/.jsonl path or a HF dataset id."""
    p = Path(spec).expanduser()
    if p.exists() and p.is_file():
        recs = read_local_records(p)
        return recs[:limit] if limit else recs
    from datasets import load_dataset
    token = settings.hf_token()
    kw: Dict[str, Any] = {"token": token} if token else {}
    try:
        ds = load_dataset(spec, split=split, **kw)
    except ValueError:
        dd = load_dataset(spec, **kw)
        ds = dd[list(dd.keys())[0]]
    except Exception as e:
        raise RuntimeError(f"Cannot load dataset '{spec}': {e}") from e
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [dict(r) for r in ds]


def load_prompts(spec: str, n: int) -> List[str]:
    recs = load_records(spec, limit=None)
    out: List[str] = []
    for r in recs:
        t = r.get("text") or r.get("prompt") or r.get("instruction") or r.get("question")
        if t is None:
            for v in r.values():
                if isinstance(v, str):
                    t = v
                    break
        if t and str(t).strip():
            out.append(str(t).strip())
        if len(out) >= n:
            break
    if not out:
        raise RuntimeError(f"Dataset '{spec}' contains no usable text (expected a 'text' column).")
    return out
