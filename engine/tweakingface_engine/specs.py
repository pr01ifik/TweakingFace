"""Job parameter specs: defaults and required keys (kept light; no heavy imports)."""
from __future__ import annotations

from typing import Any, Dict, List

SPECS: Dict[str, Dict[str, Any]] = {
    "download": {
        "required": ["repo_id"],
        "defaults": {"revision": None, "allow_patterns": None, "variant_files": None, "destination": None},
    },
    "abliterate": {
        "required": ["model_id", "output_name"],
        "defaults": {
            "harmful_dataset": "mlabonne/harmful_behaviors",
            "harmless_dataset": "mlabonne/harmless_alpaca",
            "n_samples": 128, "layer": None, "layer_fraction": 0.6, "scale": 1.0,
            "method": "projection", "targets": ["embed", "o_proj", "down_proj"],
            "dtype": "bfloat16",
        },
    },
    "finetune": {
        "required": ["model_id", "output_name", "dataset"],
        "defaults": {
            "dataset_format": "auto", "method": "lora", "backend": "auto", "rank": 16,
            "alpha": 32, "dropout": 0.05, "learning_rate": 1e-4, "epochs": 1,
            "max_steps": None, "batch_size": 1, "grad_accum": 4, "max_seq_len": 2048,
            "target_modules": "all-linear", "fuse": True,
        },
    },
    "merge": {
        "required": ["models", "output_name"],
        "defaults": {"base_model_id": None, "method": "linear", "t": 0.5, "density": 0.5},
    },
    "quantize": {
        "required": ["model_id", "output_name"],
        "defaults": {"target": "mlx", "bits": 4, "gguf_type": "Q4_K_M", "group_size": 64},
    },
    "prune": {
        "required": ["model_id", "output_name"],
        "defaults": {"method": "layer_drop", "n_layers": 4, "layers": None, "calibration_samples": 64},
    },
    "distill": {
        "required": ["teacher_id", "student_id", "dataset", "output_name"],
        "defaults": {"temperature": 2.0, "alpha": 0.5, "max_steps": 500,
                     "learning_rate": 5e-5, "lora": True},
    },
    "persona": {
        "required": ["model_id", "name", "system_prompt"],
        "defaults": {"parameters": {}, "template": None, "target": "ollama"},
    },
    "export": {
        "required": ["model_id"],
        "defaults": {"target": "ollama", "gguf_type": "Q8_0"},
    },
}

ENUMS = {
    "abliterate": {"method": ["projection", "norm_preserving"]},
    "finetune": {"dataset_format": ["auto", "chat", "alpaca", "text", "preference"],
                 "method": ["lora", "qlora", "dora", "full", "dpo"], "backend": ["auto", "mlx", "torch"]},
    "merge": {"method": ["linear", "slerp", "task_arithmetic", "ties", "dare_ties"]},
    "quantize": {"target": ["mlx", "gguf"]},
    "prune": {"method": ["layer_drop"]},
    "persona": {"target": ["ollama", "lmstudio", "file"]},
    "export": {"target": ["ollama", "lmstudio", "gguf"]},
}


def build_params(kind: str, body: dict) -> dict:
    """Merge defaults, check required keys and enums. Raises ValueError."""
    spec = SPECS[kind]
    missing = [k for k in spec["required"] if body.get(k) in (None, "", [])]
    if missing:
        raise ValueError(f"Missing required parameter(s) for '{kind}': {', '.join(missing)}")
    params = dict(spec["defaults"])
    params.update({k: v for k, v in body.items() if k != "hf_token"})
    for key, allowed in ENUMS.get(kind, {}).items():
        if params.get(key) not in allowed:
            raise ValueError(f"Invalid value for '{key}': {params.get(key)!r} (allowed: {', '.join(allowed)})")
    return params


def model_refs(kind: str, params: dict) -> List[str]:
    ids: List[str] = []
    for k in ("model_id", "teacher_id", "student_id", "base_model_id"):
        if params.get(k):
            ids.append(params[k])
    if kind == "merge":
        for m in params.get("models") or []:
            if isinstance(m, dict) and m.get("model_id"):
                ids.append(m["model_id"])
    return ids
