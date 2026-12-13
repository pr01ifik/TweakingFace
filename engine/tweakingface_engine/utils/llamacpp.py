"""Locate llama.cpp tools (convert_hf_to_gguf.py, llama-quantize)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

from .. import settings

INSTALL_HELP = (
    "llama.cpp was not found. Install it (e.g. `brew install llama.cpp`, or clone "
    "https://github.com/ggml-org/llama.cpp and build it with cmake) and set 'llama_cpp_dir' in "
    "Settings to the llama.cpp folder (containing convert_hf_to_gguf.py and the build/bin/llama-quantize "
    "binary), or put `llama-quantize` on your PATH.")


def find() -> Dict[str, Optional[str]]:
    d = settings.load().llama_cpp_dir
    quant: Optional[str] = None
    convert: Optional[str] = None
    if d:
        base = Path(d).expanduser()
        for c in (base / "build" / "bin" / "llama-quantize", base / "llama-quantize",
                  base / "bin" / "llama-quantize", base / "quantize"):
            if c.exists():
                quant = str(c)
                break
        for c in (base / "convert_hf_to_gguf.py", base / "bin" / "convert_hf_to_gguf.py",
                  base / "share" / "llama.cpp" / "convert_hf_to_gguf.py"):
            if c.exists():
                convert = str(c)
                break
    if quant is None:
        quant = shutil.which("llama-quantize")
    if convert is None:
        convert = shutil.which("convert_hf_to_gguf.py")
        if convert is None and quant:
            q = Path(quant).resolve()
            for c in (q.parent / "convert_hf_to_gguf.py", q.parent.parent / "convert_hf_to_gguf.py",
                      q.parent.parent.parent / "convert_hf_to_gguf.py",
                      q.parent.parent / "share" / "llama.cpp" / "convert_hf_to_gguf.py"):
                if c.exists():
                    convert = str(c)
                    break
    return {"quantize": quant, "convert": convert}


def available() -> bool:
    return find()["quantize"] is not None


def ollama_cli() -> Optional[str]:
    p = shutil.which("ollama")
    if p:
        return p
    for c in ("/usr/local/bin/ollama", "/opt/homebrew/bin/ollama",
              "/Applications/Ollama.app/Contents/Resources/ollama"):
        if Path(c).exists():
            return c
    return None


def ollama_running() -> bool:
    try:
        import httpx
        return httpx.get("http://localhost:11434/api/version", timeout=0.4).status_code == 200
    except Exception:
        return False


def hf_to_gguf(ctx, model_dir: str, outfile: str, outtype: str = "f16") -> None:
    """Run convert_hf_to_gguf.py. outtype in f32,f16,bf16,q8_0,..."""
    tools = find()
    if not tools["convert"]:
        raise RuntimeError("convert_hf_to_gguf.py not found. " + INSTALL_HELP)
    cmd = [sys.executable, tools["convert"], str(model_dir), "--outfile", str(outfile), "--outtype", outtype]
    rc = ctx.run_subprocess(cmd)
    if rc != 0 or not Path(outfile).exists():
        raise RuntimeError(
            f"convert_hf_to_gguf.py failed (exit {rc}). The architecture may not be supported by your "
            "llama.cpp version, or its Python requirements are missing (see job logs).")


def quantize_gguf(ctx, src_gguf: str, dst_gguf: str, qtype: str) -> None:
    tools = find()
    if not tools["quantize"]:
        raise RuntimeError(INSTALL_HELP)
    rc = ctx.run_subprocess([tools["quantize"], str(src_gguf), str(dst_gguf), qtype])
    if rc != 0 or not Path(dst_gguf).exists():
        raise RuntimeError(f"llama-quantize failed (exit {rc}); see job logs.")


DIRECT_TYPES = {"F32": "f32", "F16": "f16", "BF16": "bf16", "Q8_0": "q8_0"}


def safetensors_to_gguf(ctx, model_dir: str, out_dir: Path, base_name: str, gguf_type: str) -> Path:
    """Convert an HF model dir to a GGUF file of the requested type."""
    gguf_type = gguf_type.upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{base_name}-{gguf_type}.gguf"
    if gguf_type in DIRECT_TYPES:
        ctx.progress(0.1, f"Converting to GGUF ({gguf_type})")
        hf_to_gguf(ctx, model_dir, str(final), DIRECT_TYPES[gguf_type])
        return final
    if not find()["quantize"]:
        raise RuntimeError(INSTALL_HELP)
    tmp = out_dir / f"{base_name}-F16.tmp.gguf"
    ctx.progress(0.1, "Converting to GGUF (F16)")
    hf_to_gguf(ctx, model_dir, str(tmp), "f16")
    ctx.check_cancel()
    ctx.progress(0.6, f"Quantizing to {gguf_type}")
    try:
        quantize_gguf(ctx, str(tmp), str(final), gguf_type)
    finally:
        tmp.unlink(missing_ok=True)
    return final
