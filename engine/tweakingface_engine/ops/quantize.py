"""Quantization: MLX (mlx_lm convert) or GGUF (llama.cpp)."""
from __future__ import annotations

import re
import shutil
import sys
from typing import Any, Dict

from ..utils import llamacpp, modelio


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    m = modelio.require_editable(p["model_id"], ctx)
    target = p["target"]
    out = modelio.prepare_output(p["output_name"])
    try:
        if target == "mlx":
            bits = int(p.get("bits", 4))
            if bits not in (2, 3, 4, 6, 8):
                raise ValueError("bits must be one of 2, 3, 4, 6, 8")
            gs = int(p.get("group_size", 64))
            # mlx_lm refuses an existing mlx-path, so convert into a fresh subfolder then move up.
            tmp = out / "_mlx_tmp"
            ctx.progress(0.05, f"Quantizing to {bits}-bit MLX")
            pat = re.compile(r"(\d+(?:\.\d+)?)%")
            cmd = [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", m["path"], "--mlx-path", str(tmp),
                   "-q", "--q-bits", str(bits), "--q-group-size", str(gs)]
            rc = ctx.run_subprocess(cmd, on_line=lambda l: (
                ctx.progress(0.1 + 0.8 * float(pat.search(l).group(1)) / 100) if pat.search(l) else None))
            if rc != 0 or not tmp.exists():
                raise RuntimeError(f"mlx_lm convert failed (exit {rc}); see job logs.")
            for f in tmp.iterdir():
                shutil.move(str(f), str(out / f.name))
            tmp.rmdir()
            modelio.write_model_card(
                out, out.name, m["name"],
                f"## Modification: quantization\n\nMLX affine quantization, {bits}-bit, group size {gs}.", ["quantization", "mlx"])
            return {"output_path": str(out), "format": "mlx", "bits": bits}
        # gguf
        if m["format"] != "safetensors":
            raise ValueError("GGUF conversion needs a Hugging Face safetensors model (not MLX).")
        qtype = p.get("gguf_type", "Q4_K_M")
        f = llamacpp.safetensors_to_gguf(ctx, m["path"], out, out.name, qtype)
        return {"output_path": str(out), "gguf_file": str(f), "format": "gguf", "gguf_type": qtype}
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
