"""Persona / system prompt: Modelfile (Ollama), LM Studio preset, or plain files."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict

from .. import settings
from ..utils import llamacpp, modelio


def _q(s: str) -> str:
    return '"""' + s.replace('"""', '\\"\\"\\"') + '"""'


def build_modelfile(from_ref: str, system: str, parameters: Dict[str, Any], template: str | None) -> str:
    lines = [f"FROM {from_ref}"]
    if template:
        lines.append(f"TEMPLATE {_q(template)}")
    lines.append(f"SYSTEM {_q(system)}")
    for k, v in (parameters or {}).items():
        vals = v if isinstance(v, list) else [v]
        for x in vals:
            if isinstance(x, bool):
                x = str(x).lower()
            sx = str(x)
            if k == "stop":
                sx = json.dumps(sx)
            lines.append(f"PARAMETER {k} {sx}")
    return "\n".join(lines) + "\n"


_LMS_KEYS = {
    "temperature": ("llm.prediction.temperature", False),
    "top_p": ("llm.prediction.topPSampling", True),
    "top_k": ("llm.prediction.topKSampling", True),
    "repeat_penalty": ("llm.prediction.repeatPenalty", True),
    "num_predict": ("llm.prediction.maxPredictedTokens", True),
    "min_p": ("llm.prediction.minPSampling", True),
}


def build_lmstudio_preset(name: str, system: str, parameters: Dict[str, Any]) -> dict:
    fields = [{"key": "llm.prediction.systemPrompt", "value": system}]
    for k, v in (parameters or {}).items():
        if k in _LMS_KEYS:
            key, checked = _LMS_KEYS[k]
            fields.append({"key": key, "value": {"checked": True, "value": v} if checked else v})
    return {"identifier": f"@local:{name}", "name": name, "changed": True,
            "operation": {"fields": fields}, "load": {"fields": []}}


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    m = modelio.resolve_model(p["model_id"])
    name = modelio.safe_name(p["name"])
    target = p["target"]
    system = p["system_prompt"]
    params = p.get("parameters") or {}
    ctx.progress(0.1, "Preparing")
    persona_dir = settings.app_dir() / "personas" / name
    persona_dir.mkdir(parents=True, exist_ok=True)

    if target == "lmstudio":
        preset = build_lmstudio_preset(name, system, params)
        pdir = Path(settings.load().lmstudio_dir).expanduser().parent / "config-presets"
        pdir.mkdir(parents=True, exist_ok=True)
        f = pdir / f"{name}.preset.json"
        f.write_text(json.dumps(preset, indent=2, ensure_ascii=False))
        ctx.log(f"Wrote LM Studio preset: {f}")
        unsupported = [k for k in params if k not in _LMS_KEYS]
        if unsupported:
            ctx.log(f"Parameters not supported by LM Studio presets and ignored: {unsupported}")
        return {"output_path": str(f), "target": "lmstudio",
                "note": f"Preset created. In LM Studio, load '{m['name']}' and pick the preset '{name}'."}

    # ollama / file -> Modelfile
    if m["source"] == "ollama":
        from_ref = m["name"]
    elif m["format"] == "gguf":
        from_ref = m["path"]
    else:
        from_ref = m["path"]
    mf_text = build_modelfile(from_ref, system, params, p.get("template"))
    mf = persona_dir / "Modelfile"
    mf.write_text(mf_text)
    (persona_dir / "persona.json").write_text(json.dumps(
        {"name": name, "model": m["name"], "system_prompt": system, "parameters": params,
         "template": p.get("template")}, indent=2, ensure_ascii=False))
    ctx.log(f"Wrote Modelfile: {mf}")
    if target == "file":
        return {"output_path": str(mf), "target": "file"}

    if m["format"] != "gguf":
        raise RuntimeError(
            "This model is in safetensors/MLX format, which Ollama cannot use directly here: convert it to "
            "GGUF first with the Export job (target 'ollama' or 'gguf'), then apply the persona to the "
            f"exported model. A Modelfile was still written to {mf} for reference.")
    cli = llamacpp.ollama_cli()
    if not cli:
        raise RuntimeError(f"The 'ollama' command was not found. Install Ollama (https://ollama.com) and run: "
                           f"ollama create {name} -f \"{mf}\". The Modelfile was written to {mf}.")
    ctx.progress(0.4, "ollama create")
    rc = ctx.run_subprocess([cli, "create", name, "-f", str(mf)])
    if rc != 0:
        raise RuntimeError(f"`ollama create` failed (exit {rc}). Is the Ollama server running? See job logs.")
    return {"output_path": str(mf), "target": "ollama", "ollama_model": name}
