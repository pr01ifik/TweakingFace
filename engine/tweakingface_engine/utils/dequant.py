"""Convertibility rules and automatic dequantization of GGUF / quantized-MLX models.

Quantized models are not directly editable. When convertible, a full-precision copy is written to
``~/TweakingFace/cache/dequant/<model_id>/`` (marker file ``.complete`` written last) and reused.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

from .. import settings
from .modelio import JobCancelled

MARKER = ".complete"
_FALLBACK_GGUF_ARCHS = [
    "llama", "mistral", "qwen2", "qwen2_moe", "gpt_oss", "lfm2", "qwen3", "qwen3_moe", "falcon", "phi3",
    "bloom", "t5", "stablelm", "gpt2", "starcoder2", "mamba", "nemotron", "gemma2", "gemma3", "gemma4",
    "umt5", "deci", "minimax_m2"]
_NOT_ARCHS = {"general", "tokenizer"}
_archs_cache: Optional[set] = None

# approximate bits per weight of common GGUF quantizations
_BPW = {"F32": 32, "F16": 16, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5,
        "Q5_0": 5.5, "Q5_1": 6.0, "Q4_K_M": 4.85, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q4_1": 5.0,
        "Q3_K_L": 4.3, "Q3_K_M": 3.9, "Q3_K_S": 3.5, "Q2_K": 3.0, "IQ4_NL": 4.5}


def gguf_supported_architectures() -> set:
    """Architectures the installed transformers GGUF loader supports (cached)."""
    global _archs_cache
    if _archs_cache is None:
        archs = None
        for modname in ("transformers.modeling_gguf_pytorch_utils", "transformers.integrations.ggml"):
            try:
                mod = importlib.import_module(modname)
                val = getattr(mod, "GGUF_SUPPORTED_ARCHITECTURES", None)
                if val:
                    archs = set(val)
                    break
            except Exception:
                continue
        _archs_cache = {a for a in (archs or set(_FALLBACK_GGUF_ARCHS)) if a not in _NOT_ARCHS}
    return _archs_cache


def estimate_gguf_dequant_bytes(file_size: int, quant: Optional[str]) -> int:
    bpw = _BPW.get((quant or "").upper(), 4.5)
    return int(file_size * 16.0 / bpw)


def estimate_mlx_dequant_bytes(dir_size: int, bits: int) -> int:
    return int(dir_size * 16.0 / (bits + 0.5))


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def gguf_convertibility(arch: Optional[str], quant: Optional[str], size: int, is_file: bool = True) -> Tuple[bool, Optional[str]]:
    if not is_file:
        return False, ("This model is only served by a running Ollama (no GGUF file on disk), so it cannot be "
                       "converted. Use Model Search to fetch the original Hugging Face model.")
    if not arch:
        return False, ("Could not read the GGUF architecture. Use Model Search to fetch the original "
                       "full-precision model.")
    if arch not in gguf_supported_architectures():
        return False, (f"GGUF architecture '{arch}' is not supported by the dequantizer (transformers GGUF "
                       f"loader). Use Model Search to fetch the original full-precision model.")
    q = quant or "quantized"
    return True, (f"GGUF {q} — will be dequantized to full precision (≈{_gb(estimate_gguf_dequant_bytes(size, quant))}) "
                  f"before editing; quality is limited by the quantization.")


def mlx_convertibility(cfg: dict, size: int) -> Tuple[bool, Optional[str]]:
    """Convertibility of a config with a `quantization` entry (MLX affine) or a foreign quantization_config."""
    q = cfg.get("quantization")
    if not isinstance(q, dict):
        qc = cfg.get("quantization_config")
        method = (qc or {}).get("quant_method", "quantized") if isinstance(qc, dict) else "quantized"
        return False, (f"Quantization format '{method}' cannot be dequantized here. Use Model Search to fetch "
                       f"the original full-precision model.")
    modes = {str(q.get("mode", "affine")).lower()}
    for v in q.values():
        if isinstance(v, dict):
            modes.add(str(v.get("mode", "affine")).lower())
    bad = sorted(modes - {"affine"})
    if bad:
        return False, (f"{'/'.join(m.upper() for m in bad)} quantization cannot be dequantized with MLX. "
                       f"Use Model Search to fetch the original full-precision model.")
    mt = cfg.get("model_type")
    if importlib.util.find_spec("mlx_lm") is None:
        return False, "mlx-lm is not installed, so this quantized MLX model cannot be dequantized."
    if mt and importlib.util.find_spec(f"mlx_lm.models.{mt}") is None:
        return False, (f"mlx-lm does not support model type '{mt}'. Use Model Search to fetch the original "
                       f"full-precision model.")
    bits = int(q.get("bits", 4))
    return True, (f"MLX {bits}-bit — will be dequantized to full precision (≈{_gb(estimate_mlx_dequant_bytes(size, bits))}) "
                  f"before editing (bf16 MLX/HF-format folder); quality is limited by the quantization.")


# ---------------------------------------------------------------- conversion

def cache_dir(model_id: str) -> Path:
    return settings.app_dir() / "cache" / "dequant" / model_id


def is_complete(d: Path) -> bool:
    return (d / MARKER).exists()


def _free_bytes(path: Path) -> int:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def _convert_gguf(ctx, src: Path, tmp: Path, dtype: str) -> None:
    """Dequantize a GGUF file into an HF folder (heavy; monkeypatched in tests)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    stage = tmp.parent / (tmp.name + "_src")
    stage.mkdir(parents=True, exist_ok=True)
    try:
        link = stage / "model.gguf"  # blobs (e.g. Ollama) may lack the .gguf suffix
        link.symlink_to(src.resolve())
        ctx.progress(None, f"Dequantizing {src.stem}… (loading)")
        model = AutoModelForCausalLM.from_pretrained(str(stage), gguf_file="model.gguf", dtype=td)
        ctx.check_cancel()
        try:
            tok = AutoTokenizer.from_pretrained(str(stage), gguf_file="model.gguf")
        except Exception as e:  # noqa: BLE001
            ctx.log(f"Tokenizer could not be built from the GGUF: {e}")
            tok = None
        ctx.progress(None, f"Dequantizing {src.stem}… (saving)")
        # weights are already dequantized to dense tensors: drop the GGUF quantizer so save_pretrained works
        for obj in (model, getattr(model, "config", None)):
            for attr in ("hf_quantizer", "quantization_config"):
                if obj is not None and getattr(obj, attr, None) is not None:
                    try:
                        setattr(obj, attr, None)
                    except Exception:
                        pass
        if hasattr(model, "is_quantized"):
            model.is_quantized = False
        model.save_pretrained(str(tmp), safe_serialization=True, max_shard_size="5GB")
        if tok is not None:
            tok.save_pretrained(str(tmp))
        del model
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _convert_mlx(ctx, src: Path, tmp: Path, dtype: str) -> None:
    """Dequantize an affine-quantized MLX folder via mlx_lm (monkeypatched in tests)."""
    pat = re.compile(r"(\d+(?:\.\d+)?)%")

    def on_line(line: str) -> None:
        m = pat.search(line)
        if m:
            ctx.progress(0.05 + 0.9 * float(m.group(1)) / 100)

    cmd = [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", str(src), "--mlx-path", str(tmp),
           "--dequantize", "--dtype", {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}[dtype]]
    rc = ctx.run_subprocess(cmd, on_line=on_line)
    if rc != 0 or not tmp.exists():
        raise RuntimeError(f"mlx_lm dequantization failed (exit {rc}); see job logs.")


def ensure_dequantized(ctx, m: dict, dtype: str = "bfloat16") -> dict:
    """Return a copy of model dict `m` pointing at a full-precision folder (converting if needed)."""
    if m.get("editable"):
        return m
    if not m.get("convertible"):
        raise ValueError(f"Model '{m['name']}' ({m['format']}) cannot be edited or converted: "
                         f"{m.get('conversion_note') or m.get('notes') or 'unsupported format'}")
    dest = cache_dir(m["id"])
    if not is_complete(dest):
        need = _estimate(m)
        root = dest.parent
        root.mkdir(parents=True, exist_ok=True)
        free = _free_bytes(root)
        if free < int(need * 1.15) + 500_000_000:
            raise RuntimeError(
                f"Not enough free disk space to dequantize '{m['name']}': need about {_gb(int(need * 1.15))}, "
                f"only {_gb(free)} free on the cache volume ({root}).")
        ctx.progress(0.02, f"Dequantizing {m['name']}…")
        ctx.log(f"Dequantizing {m['name']} ({m['format']}) to {dest} (≈{_gb(need)}, {dtype})")
        shutil.rmtree(dest, ignore_errors=True)
        tmp = root / f"{m['id']}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            if m["format"] == "gguf":
                tmp.mkdir(parents=True)
                _convert_gguf(ctx, Path(m["path"]), tmp, dtype)
            else:
                _convert_mlx(ctx, Path(m["path"]), tmp, dtype)
            ctx.check_cancel()
            (tmp / MARKER).write_text(json.dumps({"source": m["path"], "name": m["name"], "dtype": dtype}))
            tmp.rename(dest)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        ctx.log("Dequantization complete.")
    else:
        ctx.log(f"Reusing dequantized copy of {m['name']} at {dest}")
    out = dict(m)
    out.update(path=str(dest), editable=True, convertible=False, quantization=None,
               format="mlx" if m["format"] == "mlx" else "safetensors", notes=None,
               conversion_note=None, dequantized_from=m["path"])
    return out


def _estimate(m: dict) -> int:
    if m["format"] == "gguf":
        return estimate_gguf_dequant_bytes(m.get("size_bytes") or 0, m.get("quantization"))
    bits = 4
    mm = re.match(r"(\d+)bit", m.get("quantization") or "")
    if mm:
        bits = int(mm.group(1))
    return estimate_mlx_dequant_bytes(m.get("size_bytes") or 0, bits)
