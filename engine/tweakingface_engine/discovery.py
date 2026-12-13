"""Model discovery: Ollama, LM Studio, Hugging Face cache, TweakingFace outputs, imported folders."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

from . import settings
from .utils import dequant, gguf_meta

_cache: List[dict] = []
_cache_lock = threading.RLock()
_gguf_cache: Dict[tuple, dict] = {}

GGUF_NOTE = ("GGUF is a quantized inference format: weights cannot be edited directly. "
             "Use Persona or Export for this model, or download the original Hugging Face "
             "weights (see /models/{id}/source) to run weight-level operations.")
QUANT_NOTE = "Quantized weights are not editable. Use the original full-precision (non-quantized) model."


def make_id(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


def imports_path() -> Path:
    return settings.app_dir() / "imports.json"


def load_imports() -> List[str]:
    p = imports_path()
    if p.exists():
        try:
            return list(json.loads(p.read_text()))
        except Exception:
            return []
    return []


def save_imports(paths: List[str]) -> None:
    p = imports_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(set(paths)), indent=2))


def dir_size(path: Path) -> int:
    total = 0
    for root, _d, files in os.walk(path):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size  # follows symlinks (HF cache)
            except OSError:
                pass
    return total


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


_PARAM_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*([BbMmKk])(?![a-zA-Z])")
_QUANT_RE = re.compile(r"(?i)(?<![a-z0-9])((?:IQ|Q)\d(?:_[A-Z0-9]+)*|F16|BF16|F32|\d+bit)(?![a-z0-9])")


def guess_params(name: str, config: Optional[dict] = None) -> Optional[str]:
    m = _PARAM_RE.search(name)
    if m:
        return f"{m.group(1)}{m.group(2).upper()}"
    if config:
        try:
            h, L = config["hidden_size"], config["num_hidden_layers"]
            v = config.get("vocab_size", 0)
            ff = config.get("intermediate_size", 4 * h)
            n = L * (4 * h * h + 3 * h * ff) + 2 * v * h
            return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"
        except Exception:
            return None
    return None


def guess_quant(name: str) -> Optional[str]:
    m = _QUANT_RE.search(name)
    return m.group(1).upper().replace("BIT", "bit") if m else None


def _config_quant(cfg: dict) -> Optional[str]:
    q = cfg.get("quantization")
    if isinstance(q, dict) and "bits" in q:
        return f"{q['bits']}bit"
    q = cfg.get("quantization_config")
    if isinstance(q, dict):
        if "bits" in q:
            return f"{q['bits']}bit"
        return str(q.get("quant_method") or "quantized")
    return None


def _gguf_info(path: Path) -> dict:
    try:
        st = path.stat()
        key = (str(path), st.st_mtime, st.st_size)
    except OSError:
        return {}
    if key not in _gguf_cache:
        meta = gguf_meta.read_metadata(path)
        _gguf_cache[key] = {"meta": meta, **gguf_meta.describe(meta)}
    return _gguf_cache[key]


def _model(*, name, source, fmt, path, size, architecture=None, parameters=None,
           quantization=None, editable=False, notes=None, key=None,
           convertible=False, conversion_note=None) -> dict:
    return {
        "id": make_id(key or str(path)), "name": name, "source": source, "format": fmt,
        "path": str(path), "size_bytes": int(size), "architecture": architecture,
        "parameters": parameters, "quantization": quantization, "editable": bool(editable),
        "notes": notes,
        "convertible": bool(convertible and not editable),
        "conversion_note": None if editable else conversion_note,
    }


def model_from_gguf(path: Path, name: str, source: str, key: Optional[str] = None,
                    size: Optional[int] = None) -> dict:
    info = _gguf_info(path)
    sz = size if size is not None else (path.stat().st_size if path.exists() else 0)
    quant = info.get("quantization") or guess_quant(name)
    conv, conv_note = dequant.gguf_convertibility(info.get("architecture"), quant, sz, is_file=path.is_file())
    return _model(
        name=name, source=source, fmt="gguf", path=path,
        size=size if size is not None else (path.stat().st_size if path.exists() else 0),
        architecture=info.get("architecture"),
        parameters=info.get("parameters") or guess_params(name),
        quantization=info.get("quantization") or guess_quant(name),
        editable=False, notes=GGUF_NOTE, key=key, convertible=conv, conversion_note=conv_note)


def model_from_dir(path: Path, name: str, source: str, mlx_hint: bool = False) -> Optional[dict]:
    """Build a Model for an HF-style folder (safetensors / MLX), or None."""
    cfg_p = path / "config.json"
    has_st = any(path.glob("*.safetensors"))
    if not cfg_p.exists() or not has_st:
        return None
    cfg = _read_json(cfg_p)
    archs = cfg.get("architectures") or []
    q = _config_quant(cfg)
    is_mlx_q = isinstance(cfg.get("quantization"), dict)
    fmt = "mlx" if (is_mlx_q or mlx_hint) else "safetensors"
    editable = q is None
    size = dir_size(path)
    conv, conv_note = (False, None) if editable else dequant.mlx_convertibility(cfg, size)
    return _model(
        name=name, source=source, fmt=fmt, path=path, size=size,
        architecture=archs[0] if archs else (cfg.get("model_type")),
        parameters=guess_params(name, cfg), quantization=q,
        editable=editable, notes=None if editable else QUANT_NOTE,
        convertible=conv, conversion_note=conv_note)


# ---------- sources ----------

def discover_ollama() -> List[dict]:
    out: List[dict] = []
    root = Path(settings.load().ollama_dir).expanduser()
    mroot = root / "manifests"
    seen_names = set()
    if mroot.exists():
        for manifest in mroot.rglob("*"):
            if not manifest.is_file():
                continue
            rel = manifest.relative_to(mroot).parts  # registry/ns/name/tag
            if len(rel) < 4:
                continue
            registry, ns, name, tag = rel[0], "/".join(rel[1:-2]), rel[-2], rel[-1]
            data = _read_json(manifest)
            blob = None
            for layer in data.get("layers", []):
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    blob = root / "blobs" / layer["digest"].replace(":", "-")
                    break
            if blob is None or not blob.exists():
                continue
            display = f"{name}:{tag}" if ns == "library" else f"{ns}/{name}:{tag}"
            seen_names.add(display)
            m = model_from_gguf(blob, display, "ollama", key=str(manifest), size=blob.stat().st_size)
            if not m["parameters"]:
                m["parameters"] = guess_params(f"{name}:{tag}")
            out.append(m)
    # running server
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=0.4)
        if r.status_code == 200:
            for t in r.json().get("models", []):
                nm = t.get("name") or t.get("model")
                if not nm or nm in seen_names or nm.replace(":latest", "") in seen_names:
                    continue
                det = t.get("details") or {}
                out.append(_model(
                    name=nm, source="ollama", fmt="gguf", path=f"ollama://{nm}", size=t.get("size", 0),
                    architecture=det.get("family"), parameters=det.get("parameter_size"),
                    quantization=det.get("quantization_level"), editable=False, notes=GGUF_NOTE,
                    key=f"ollama://{nm}",
                    convertible=False,
                    conversion_note=dequant.gguf_convertibility(None, None, 0, is_file=False)[1]))
    except Exception:
        pass
    return out


def _scan_lmstudio_root(root: Path, source: str = "lmstudio") -> List[dict]:
    out: List[dict] = []
    if not root.exists():
        return out
    for pub in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for repo in sorted(p for p in pub.iterdir() if p.is_dir() and not p.name.startswith(".")):
            name = f"{pub.name}/{repo.name}"
            ggufs = [g for g in repo.rglob("*.gguf") if "mmproj" not in g.name.lower()]
            if ggufs:
                for g in sorted(ggufs):
                    label = name if len(ggufs) == 1 else f"{name}/{g.stem}"
                    out.append(model_from_gguf(g, label, source))
            else:
                m = model_from_dir(repo, name, source, mlx_hint=(pub.name == "mlx-community"))
                if m:
                    out.append(m)
    return out


def discover_lmstudio() -> List[dict]:
    roots = [Path(settings.load().lmstudio_dir).expanduser(),
             settings.home() / ".cache" / "lm-studio" / "models"]
    out, seen = [], set()
    for r in roots:
        try:
            rr = str(r.resolve())
        except OSError:
            rr = str(r)
        if rr in seen:
            continue
        seen.add(rr)
        out.extend(_scan_lmstudio_root(r))
    return out


def hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    base = os.environ.get("HF_HOME") or str(settings.home() / ".cache" / "huggingface")
    return Path(base) / "hub"


def discover_huggingface() -> List[dict]:
    out: List[dict] = []
    hub = hf_hub_dir()
    if not hub.exists():
        return out
    for d in sorted(hub.glob("models--*")):
        parts = d.name.split("--")[1:]
        if len(parts) < 2:
            continue
        repo_id = parts[0] + "/" + "--".join(parts[1:])
        snaps = d / "snapshots"
        if not snaps.exists():
            continue
        rev_dirs = [s for s in snaps.iterdir() if s.is_dir()]
        if not rev_dirs:
            continue
        chosen = None
        ref = d / "refs" / "main"
        if ref.exists():
            c = snaps / ref.read_text().strip()
            if c.is_dir():
                chosen = c
        if chosen is None:
            chosen = max(rev_dirs, key=lambda s: s.stat().st_mtime)
        ggufs = [g for g in chosen.glob("*.gguf") if "mmproj" not in g.name.lower()]
        if ggufs:
            for g in sorted(ggufs):
                out.append(model_from_gguf(g, f"{repo_id}/{g.stem}" if len(ggufs) > 1 else repo_id, "huggingface"))
            continue
        m = model_from_dir(chosen, repo_id, "huggingface", mlx_hint=repo_id.startswith("mlx-community/"))
        if m:
            out.append(m)
    return out


def discover_tweakingface() -> List[dict]:
    out: List[dict] = []
    root = settings.output_dir()
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = model_from_dir(d, d.name, "tweakingface")
        if m:
            out.append(m)
            continue
        ggufs = list(d.glob("*.gguf"))
        for g in ggufs:
            out.append(model_from_gguf(g, d.name if len(ggufs) == 1 else f"{d.name}/{g.stem}", "tweakingface"))
    return out


def discover_local() -> List[dict]:
    out: List[dict] = []
    for p in load_imports():
        m = describe_path(Path(p), "local")
        if m:
            out.append(m)
    return out


def describe_path(path: Path, source: str = "local") -> Optional[dict]:
    path = path.expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return model_from_gguf(path, path.stem, source)
    if path.is_dir():
        m = model_from_dir(path, path.name, source, mlx_hint=False)
        if m:
            return m
        ggufs = list(path.glob("*.gguf"))
        if ggufs:
            return model_from_gguf(ggufs[0], path.name, source)
    return None


# ---------- public API ----------

def scan() -> List[dict]:
    models: List[dict] = []
    for fn in (discover_tweakingface, discover_ollama, discover_lmstudio, discover_huggingface, discover_local):
        try:
            models.extend(fn())
        except Exception:
            continue
    seen, uniq = set(), []
    for m in models:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        uniq.append(m)
    return uniq


def list_models(refresh: bool = False) -> List[dict]:
    global _cache
    with _cache_lock:
        if refresh or not _cache:
            _cache = scan()
        return list(_cache)


def invalidate() -> None:
    global _cache
    with _cache_lock:
        _cache = []


def get_model(model_id: str) -> Optional[dict]:
    for m in list_models(False):
        if m["id"] == model_id:
            return m
    for m in list_models(True):
        if m["id"] == model_id:
            return m
    return None


def import_path(path: str) -> dict:
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"Path does not exist: {path}")
    if p.is_file() and p.suffix.lower() != ".gguf":
        raise ValueError(f"Unsupported file type '{p.suffix or p.name}': import a model folder or a single .gguf file.")
    m = describe_path(p, "local")
    if m is None:
        raise ValueError(
            "No model found at this path (expected a folder with config.json + *.safetensors, or a .gguf file).")
    p = p.resolve() if p.is_file() else p
    m = describe_path(p, "local") or m
    imps = load_imports()
    imps.append(str(p))
    save_imports(imps)
    invalidate()
    return m


def source_candidates(model_id: str) -> List[str]:
    m = get_model(model_id)
    if m is None:
        raise KeyError(model_id)
    meta_c: List[str] = []
    if m["format"] == "gguf" and not m["path"].startswith("ollama://"):
        meta = _gguf_info(Path(m["path"])).get("meta", {})
        meta_c.extend(gguf_meta.source_candidates(meta))
    folder_c: List[str] = []
    name = m["name"]
    base = name.split(":")[0]
    if "/" in base and m["source"] in ("lmstudio", "huggingface", "local"):
        folder_c.append("/".join(base.split("/")[:2]))
    # GGUF repo names often end with -GGUF: derive the original repo
    derived = [re.sub(r"(?i)[-_.]gguf$", "", c) for c in folder_c]
    if m["source"] == "ollama":
        folder_c.append(base.split("/")[-1])
    cands = meta_c + derived + folder_c
    seen, res = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            res.append(c)
    return res


def delete_model(model_id: str) -> None:
    import shutil
    m = get_model(model_id)
    if m is None:
        raise KeyError(model_id)
    if m["source"] != "tweakingface":
        raise PermissionError("Only models created by TweakingFace can be deleted.")
    path = Path(m["path"])
    out_root = settings.output_dir().resolve()
    target = path if path.is_dir() else path.parent
    target = target.resolve()
    if out_root not in target.parents:
        raise PermissionError("Refusing to delete a path outside the output directory.")
    shutil.rmtree(target)
    invalidate()
