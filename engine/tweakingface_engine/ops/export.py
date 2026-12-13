"""Export a model to Ollama, LM Studio or a GGUF file."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict

from .. import settings
from ..utils import llamacpp, modelio


def _link_or_copy_tree(src: Path, dst: Path) -> None:
    def cp(s, d):
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
    shutil.copytree(src, dst, copy_function=cp, dirs_exist_ok=True)


def _ensure_gguf(ctx, m: dict, gguf_type: str, keep_dir: Path) -> Path:
    """Return a GGUF file for model m (convert from safetensors if necessary)."""
    if m["format"] == "gguf":
        return Path(m["path"])
    if m["format"] != "safetensors" or not m["editable"]:
        raise ValueError("Only full-precision Hugging Face safetensors models can be converted to GGUF "
                         "(MLX/quantized weights cannot).")
    return llamacpp.safetensors_to_gguf(ctx, m["path"], keep_dir, modelio.safe_name(m["name"].split("/")[-1]), gguf_type)


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    m = modelio.resolve_model(p["model_id"])
    target = p["target"]
    gguf_type = p.get("gguf_type", "Q8_0")
    base = modelio.safe_name(m["name"].replace(":", "-").split("/")[-1])

    if target == "gguf":
        if m["format"] == "gguf":
            raise ValueError("This model is already a GGUF file.")
        out = modelio.prepare_output(f"{base}-{gguf_type}")
        try:
            f = _ensure_gguf(ctx, m, gguf_type, out)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
        return {"output_path": str(out), "gguf_file": str(f)}

    if target == "lmstudio":
        root = Path(settings.load().lmstudio_dir).expanduser() / "tweakingface" / base
        ctx.progress(0.2, "Publishing to LM Studio")
        src = Path(m["path"])
        root.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            try:
                os.link(src, root / src.name)
            except OSError:
                shutil.copy2(src, root / src.name)
        else:
            _link_or_copy_tree(src, root)
        return {"output_path": str(root), "target": "lmstudio"}

    # ollama
    cli = llamacpp.ollama_cli()
    if m["source"] == "ollama":
        raise ValueError("This model is already in Ollama.")
    out = settings.output_dir() / f"{base}-ollama"
    out.mkdir(parents=True, exist_ok=True)
    gguf = _ensure_gguf(ctx, m, gguf_type, out)
    ctx.check_cancel()
    mf = out / "Modelfile"
    mf.write_text(f"FROM {gguf}\n")
    if not cli:
        raise RuntimeError(f"GGUF ready at {gguf}, but the 'ollama' command was not found. Install Ollama "
                           f"(https://ollama.com), then run: ollama create {base} -f \"{mf}\"")
    ctx.progress(0.85, "ollama create")
    rc = ctx.run_subprocess([cli, "create", base, "-f", str(mf)])
    if rc != 0:
        raise RuntimeError(f"`ollama create` failed (exit {rc}). Is the Ollama server running? See job logs.")
    return {"output_path": str(out), "gguf_file": str(gguf), "ollama_model": base}
