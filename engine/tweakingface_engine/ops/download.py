"""Download a model repository (or selected files) from the Hugging Face Hub.

Destinations: "lmstudio" (default for gguf/mlx) -> <lmstudio_dir>/<org>/<repo>/ ; "hf_cache" -> HF cache.
Progress is byte-accurate across all selected files.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import settings

COMPANION_PATTERNS = ["*.json", "tokenizer*", "*.model", "*.tiktoken", "*.txt", "*.jinja", "README.md",
                      "generation_config*", "chat_template*"]
SKIP_WHEN_SAFETENSORS = ("*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack", "*.onnx", "original/*",
                         "consolidated*.pth")


def _match(name: str, pats: List[str]) -> bool:
    base = name.split("/")[-1]
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(base, p) for p in pats)


def select_files(all_files: List[Tuple[str, int]], variant_files: Optional[List[str]],
                 allow_patterns: Optional[List[str]]) -> List[Tuple[str, int]]:
    """Pure file selection. variant_files wins over allow_patterns."""
    if variant_files:
        sizes = dict(all_files)
        missing = [f for f in variant_files if f not in sizes]
        if missing:
            raise RuntimeError(f"Files not found in repository: {', '.join(missing[:5])}")
        chosen = [(f, sizes[f]) for f in variant_files]
        is_weights_repo = not any(f.lower().endswith(".gguf") for f in variant_files)
        if is_weights_repo:
            have = {f for f, _ in chosen}
            for n, s in all_files:
                if n not in have and "/" not in n and _match(n, COMPANION_PATTERNS):
                    chosen.append((n, s))
                    have.add(n)
            # the index json is needed for sharded weights
            for n, s in all_files:
                if n.endswith(".safetensors.index.json") and n not in have:
                    chosen.append((n, s))
                    have.add(n)
        return chosen
    if allow_patterns:
        return [f for f in all_files if _match(f[0], allow_patterns)]
    names = [f[0] for f in all_files]
    if any(n.endswith(".safetensors") for n in names):
        return [f for f in all_files if not any(fnmatch.fnmatch(f[0], s) for s in SKIP_WHEN_SAFETENSORS)]
    return list(all_files)


def pick_destination(requested: Optional[str], selected: List[Tuple[str, int]], tags: List[str],
                     library: Optional[str], repo_id: str) -> str:
    if requested in ("lmstudio", "hf_cache"):
        return requested
    if requested not in (None, ""):
        raise RuntimeError(f"Invalid destination '{requested}' (allowed: lmstudio, hf_cache)")
    names = [n.lower() for n, _ in selected]
    if any(n.endswith(".gguf") for n in names):
        return "lmstudio"
    tl = {t.lower() for t in tags}
    if "mlx" in tl or (library or "").lower() == "mlx" or repo_id.lower().startswith("mlx-community/"):
        return "lmstudio"
    return "hf_cache"


def _model_id_for(output_path: str, downloaded: List[str]) -> Optional[str]:
    from .. import discovery
    discovery.invalidate()
    out = os.path.realpath(output_path)
    wanted = {os.path.realpath(os.path.join(out, f)) for f in downloaded if f.lower().endswith(".gguf")
              and "mmproj" not in f.lower()}
    cands = []
    for m in discovery.list_models(True):
        mp = os.path.realpath(m["path"])
        if mp == out or mp.startswith(out + os.sep):
            cands.append((mp, m))
    for mp, m in cands:
        if mp in wanted:
            return m["id"]
    return cands[0][1]["id"] if cands else None


def _make_tqdm(on_bytes):
    from tqdm.auto import tqdm as base

    class ProgressBar(base):  # type: ignore[misc]
        def __init__(self, *a, **kw):
            kw["disable"] = False
            kw["file"] = open(os.devnull, "w")  # keep the job log free of progress-bar noise
            super().__init__(*a, **kw)
            self._tf_last = 0

        def update(self, n=1):
            r = super().update(n)
            if getattr(self, "unit", "") == "B" and getattr(self, "total", None):
                on_bytes(self.n, self.total)
            else:
                on_bytes(None, None)  # still lets cancel checks run
            return r

    return ProgressBar


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = p["repo_id"].strip()
    revision = p.get("revision")
    token = settings.hf_token()
    api = HfApi(token=token)
    ctx.progress(0.0, "Listing files")
    try:
        info = api.model_info(repo_id, revision=revision, files_metadata=True, token=token)
    except Exception as e:
        raise RuntimeError(f"Cannot access Hugging Face repo '{repo_id}': {e}") from e
    all_files = [(s.rfilename, s.size or 0) for s in info.siblings or []]
    patterns = p.get("allow_patterns")
    if isinstance(patterns, str):
        patterns = [patterns]
    vfiles = p.get("variant_files")
    if isinstance(vfiles, str):
        vfiles = [vfiles]
    files = select_files(all_files, vfiles or None, patterns)
    if not files:
        raise RuntimeError("No files match the requested patterns.")
    dest = pick_destination(p.get("destination"), files, list(info.tags or []),
                            getattr(info, "library_name", None), repo_id)
    local_dir: Optional[Path] = None
    if dest == "lmstudio":
        root = Path(settings.load().lmstudio_dir).expanduser()
        local_dir = root / Path(*repo_id.split("/"))
        local_dir.mkdir(parents=True, exist_ok=True)
        ctx.log(f"Destination: {local_dir}")
    total = sum(s for _, s in files) or 1
    state = {"done": 0, "name": "", "idx": 0}

    def on_bytes(n, t):
        ctx.check_cancel()
        if n is None:
            return
        cur = min(n, t) if t else n
        ctx.progress((state["done"] + cur) / total,
                     f"Downloading {state['name']} ({state['idx']}/{len(files)})")

    bar_cls = _make_tqdm(on_bytes)
    path = None
    for i, (name, size) in enumerate(files):
        ctx.check_cancel()
        state.update(name=name, idx=i + 1)
        ctx.progress(state["done"] / total, f"Downloading {name} ({i + 1}/{len(files)})")
        ctx.log(f"Downloading {name} ({size / 1e6:.1f} MB)")
        kw: Dict[str, Any] = dict(revision=revision, token=token, tqdm_class=bar_cls)
        if local_dir is not None:
            kw["local_dir"] = str(local_dir)
        local = hf_hub_download(repo_id, name, **kw)
        state["done"] += size
        ctx.progress(state["done"] / total)
        if local_dir is None:
            depth = len(Path(name).parts) - 1
            path = str(Path(local).parents[depth])
        else:
            path = str(local_dir)
    ctx.progress(1.0, "Done")
    model_id = None
    try:
        model_id = _model_id_for(path, [n for n, _ in files])
    except Exception as e:  # noqa: BLE001
        ctx.log(f"Could not refresh library: {e}")
    return {"output_path": path, "repo_id": repo_id, "files": len(files), "size_bytes": total,
            "destination": dest, "model_id": model_id}
