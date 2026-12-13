"""Fine-tuning: MLX (mlx_lm lora + fuse) on Apple Silicon, or torch (peft + trl)."""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import settings
from ..utils import datasets_io, modelio

# ---------------------------------------------------------------- dataset conversion (pure)


def detect_format(rec: Dict[str, Any]) -> str:
    if "chosen" in rec and "rejected" in rec:
        return "preference"
    if "messages" in rec or "conversations" in rec:
        return "chat"
    if "instruction" in rec and ("output" in rec or "response" in rec):
        return "alpaca"
    if "prompt" in rec and ("completion" in rec or "response" in rec):
        return "alpaca"
    if "text" in rec:
        return "text"
    raise ValueError(f"Cannot detect dataset format from keys: {sorted(rec.keys())}")


def _norm_messages(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    msgs = rec.get("messages") or rec.get("conversations")
    out = []
    for m in msgs:
        role = m.get("role") or {"human": "user", "gpt": "assistant", "system": "system"}.get(m.get("from"), "user")
        role = {"human": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
        out.append({"role": role, "content": m.get("content", m.get("value", ""))})
    return out


def to_messages(rec: Dict[str, Any], fmt: str) -> List[Dict[str, str]]:
    if fmt == "chat":
        return _norm_messages(rec)
    if fmt == "alpaca":
        if "instruction" in rec:
            user = rec["instruction"] + (("\n\n" + rec["input"]) if rec.get("input") else "")
            ans = rec.get("output", rec.get("response", ""))
        else:
            user, ans = rec["prompt"], rec.get("completion", rec.get("response", ""))
        return [{"role": "user", "content": user}, {"role": "assistant", "content": ans}]
    raise ValueError(fmt)


def convert_records(recs: List[Dict[str, Any]], fmt: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Return (format, rows) where rows are {'messages': [...]} | {'text': str} | {'prompt','chosen','rejected'}."""
    if not recs:
        raise ValueError("The dataset is empty.")
    if fmt == "auto":
        fmt = detect_format(recs[0])
    rows: List[Dict[str, Any]] = []
    for r in recs:
        if fmt == "text":
            rows.append({"text": str(r.get("text", ""))})
        elif fmt == "preference":
            def txt(x):
                return x if isinstance(x, str) else "\n".join(m.get("content", "") for m in x if m.get("role") == "assistant")
            prompt = r.get("prompt") or r.get("instruction") or ""
            if isinstance(prompt, list):
                prompt = "\n".join(m.get("content", "") for m in prompt)
            rows.append({"prompt": prompt, "chosen": txt(r["chosen"]), "rejected": txt(r["rejected"])})
        else:
            rows.append({"messages": to_messages(r, fmt)})
    return fmt, rows


def load_dataset_rows(spec: str, fmt: str) -> Tuple[str, List[Dict[str, Any]]]:
    recs = datasets_io.load_records(spec)
    return convert_records(recs, fmt)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def linear_names_in_layer(model_dir: str) -> List[str]:
    """Names of 2-D weight matrices of decoder layer 0, relative to the layer (e.g. self_attn.q_proj)."""
    from safetensors import safe_open
    wm = modelio.weight_map(model_dir)
    names = set()
    pat = re.compile(r"^.*\blayers\.0\.(.+)\.weight$")
    for k, shard in wm.items():
        mt = pat.match(k)
        if not mt:
            continue
        with safe_open(str(Path(model_dir) / shard), "pt") as f:
            if len(f.get_slice(k).get_shape()) == 2:
                names.add(mt.group(1))
    return sorted(names)


def want_modules(spec: Any, model_dir: str) -> Optional[List[str]]:
    if spec in (None, "", "all-linear"):
        return None
    if isinstance(spec, str):
        spec = [s.strip() for s in spec.split(",") if s.strip()]
    avail = linear_names_in_layer(model_dir)
    res = [a for a in avail if any(a == s or a.endswith("." + s) for s in spec)]
    return res or None


# ---------------------------------------------------------------- MLX backend

def _is_mlx_available() -> bool:
    import importlib.util
    return sys.platform == "darwin" and importlib.util.find_spec("mlx_lm") is not None


def run_mlx(ctx, p: Dict[str, Any], m: dict, out: Path, fmt: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    method = p["method"]
    if method == "dpo":
        raise ValueError("DPO is only available with the torch backend.")
    if fmt == "preference":
        raise ValueError("Preference datasets need method 'dpo' with the torch backend.")
    work = out / "_work"
    data_dir = work / "data"
    data_dir.mkdir(parents=True)
    random.Random(0).shuffle(rows)
    bs0 = max(1, int(p["batch_size"]))
    n_val = min(len(rows) // 2, max(bs0, int(len(rows) * 0.05)))
    train, val = rows[n_val:] or rows, rows[:n_val] or rows

    def at_least(lst, k):  # mlx_lm requires >= batch_size examples per split
        return (lst * (k // len(lst) + 1))[:max(k, len(lst))]
    train, val = at_least(train, bs0), at_least(val, bs0)
    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "valid.jsonl", val)
    ctx.log(f"Dataset: {len(train)} train / {len(val)} valid ({fmt})")

    model_path = m["path"]
    quantized = m["quantization"] is not None and m["format"] == "mlx"
    if method == "qlora" and not quantized:
        ctx.progress(0.03, "Quantizing base model to 4-bit (QLoRA)")
        qdir = work / "base_q4"
        rc = ctx.run_subprocess([sys.executable, "-m", "mlx_lm", "convert", "--hf-path", model_path,
                                 "--mlx-path", str(qdir), "-q", "--q-bits", "4"])
        if rc != 0:
            raise RuntimeError("Could not quantize the base model for QLoRA (see logs).")
        model_path = str(qdir)

    bs = max(1, int(p["batch_size"]))
    iters = int(p["max_steps"]) if p.get("max_steps") else max(1, math.ceil(len(train) * float(p["epochs"]) / (bs * int(p["grad_accum"]))))
    cfg: Dict[str, Any] = {
        "lora_parameters": {"rank": int(p["rank"]), "scale": float(p["alpha"]) / max(1, int(p["rank"])),
                            "dropout": float(p["dropout"])},
    }
    keys = want_modules(p.get("target_modules"), m["path"]) if method != "full" else None
    if keys:
        cfg["lora_parameters"]["keys"] = keys
    cfg_path = work / "lora_config.yaml"
    try:
        import yaml
        cfg_path.write_text(yaml.safe_dump(cfg))
    except ImportError:  # yaml is a transitive dependency of mlx_lm, but be safe: JSON is valid YAML
        cfg_path.write_text(json.dumps(cfg))
    adapter_dir = out / "adapters" if not p.get("fuse", True) else work / "adapters"
    ft = {"lora": "lora", "qlora": "lora", "dora": "dora", "full": "full"}[method]
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--model", model_path, "--train", "--data", str(data_dir),
           "--fine-tune-type", ft, "--num-layers", "-1", "--batch-size", str(bs), "--iters", str(iters),
           "--learning-rate", str(p["learning_rate"]), "--grad-accumulation-steps", str(int(p["grad_accum"])),
           "--max-seq-length", str(int(p["max_seq_len"])), "--adapter-path", str(adapter_dir),
           "--steps-per-report", "1", "--steps-per-eval", str(max(50, iters)), "--val-batches", "2",
           "--save-every", str(max(100, iters)), "-c", str(cfg_path)]
    it_re = re.compile(r"Iter\s+(\d+)")

    def on_line(line: str) -> None:
        mt = it_re.search(line)
        if mt:
            it = int(mt.group(1))
            ctx.progress(0.08 + 0.80 * min(1.0, it / iters), f"Training step {it}/{iters}")

    ctx.progress(0.06, "Training (MLX)")
    rc = ctx.run_subprocess(cmd, on_line=on_line)
    if rc != 0:
        raise RuntimeError(f"mlx_lm lora failed (exit {rc}); see job logs.")
    ctx.check_cancel()

    result: Dict[str, Any] = {"backend": "mlx", "iters": iters}
    if p.get("fuse", True):
        ctx.progress(0.9, "Fusing adapters")
        fused = work / "fused"
        cmd = [sys.executable, "-m", "mlx_lm", "fuse", "--model", model_path, "--adapter-path", str(adapter_dir),
               "--save-path", str(fused)]
        rc = ctx.run_subprocess(cmd)
        if rc != 0:
            raise RuntimeError(f"mlx_lm fuse failed (exit {rc}); see job logs.")
        for f in fused.iterdir():
            f.rename(out / f.name)
        # keep the adapter too (small)
        (out / "adapters").mkdir(exist_ok=True)
        for f in adapter_dir.glob("*"):
            f.rename(out / "adapters" / f.name)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    result["output_path"] = str(out)
    if not p.get("fuse", True):
        result["adapter_path"] = str(out / "adapters")
    return result


# ---------------------------------------------------------------- torch backend

def run_torch(ctx, p: Dict[str, Any], m: dict, out: Path, fmt: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    import dataclasses

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

    method = p["method"]
    if method == "dpo" and fmt != "preference":
        raise ValueError("DPO needs a preference dataset (prompt / chosen / rejected).")
    if fmt == "preference" and method != "dpo":
        raise ValueError("Preference datasets require method 'dpo'.")
    if method == "qlora":
        ctx.log("QLoRA needs bitsandbytes (CUDA); falling back to standard LoRA on this machine.")
        method = "lora"
    device = modelio.device()
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    ctx.progress(0.05, "Loading model")
    tok = AutoTokenizer.from_pretrained(m["path"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m["path"], dtype=dtype, low_cpu_mem_usage=True)
    peft_cfg = None
    if method != "full":
        mods = want_modules(p.get("target_modules"), m["path"])
        peft_cfg = LoraConfig(r=int(p["rank"]), lora_alpha=int(p["alpha"]), lora_dropout=float(p["dropout"]),
                              target_modules=mods or "all-linear", task_type="CAUSAL_LM",
                              use_dora=(method == "dora"))
    ds = Dataset.from_list(rows)
    max_len = int(p["max_seq_len"])
    bs, ga = int(p["batch_size"]), int(p["grad_accum"])
    steps_per_epoch = max(1, math.ceil(len(ds) / (bs * ga)))
    total_steps = int(p["max_steps"]) if p.get("max_steps") else int(math.ceil(steps_per_epoch * float(p["epochs"])))

    base_args = dict(
        output_dir=str(out / "_trainer"), per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
        learning_rate=float(p["learning_rate"]), num_train_epochs=float(p["epochs"]),
        max_steps=int(p["max_steps"]) if p.get("max_steps") else -1, logging_steps=1, save_strategy="no",
        report_to=[], bf16=(dtype == torch.bfloat16 and device != "mps"), use_cpu=(device == "cpu"),
        remove_unused_columns=False, gradient_checkpointing=False, disable_tqdm=False,
    )

    def mk(cfg_cls, **extra):
        fields = {f.name for f in dataclasses.fields(cfg_cls)}
        args = {k: v for k, v in {**base_args, **extra}.items() if k in fields}
        return cfg_cls(**args)

    class Progress(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            ctx.progress(0.1 + 0.8 * state.global_step / max(1, total_steps),
                         f"Training step {state.global_step}/{total_steps}")
            if ctx.cancelled:
                control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                ctx.log(f"step {state.global_step}: loss {logs['loss']:.4f}")

    ctx.progress(0.08, "Training (torch)")
    if method == "dpo":
        from trl import DPOConfig, DPOTrainer
        cfg = mk(DPOConfig, max_length=max_len, max_prompt_length=max_len // 2, beta=0.1)
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                             peft_config=peft_cfg, callbacks=[Progress()])
    else:
        from trl import SFTConfig, SFTTrainer
        cfg = mk(SFTConfig, max_length=max_len, max_seq_length=max_len, packing=False,
                 dataset_text_field="text" if fmt == "text" else None)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                             peft_config=peft_cfg, callbacks=[Progress()])
    trainer.train()
    ctx.check_cancel()

    ctx.progress(0.92, "Saving")
    result: Dict[str, Any] = {"backend": "torch", "steps": total_steps}
    tm = trainer.model
    if peft_cfg is not None and p.get("fuse", True):
        tm = tm.merge_and_unload()
    elif peft_cfg is not None:
        tm.save_pretrained(out / "adapters")
        result["adapter_path"] = str(out / "adapters")
    if peft_cfg is None or p.get("fuse", True):
        tm.to("cpu").save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(out)
    import shutil
    shutil.rmtree(out / "_trainer", ignore_errors=True)
    result["output_path"] = str(out)
    return result


# ---------------------------------------------------------------- job

def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    m = modelio.resolve_model(p["model_id"])
    method = p["method"]
    backend = p["backend"]
    if backend == "auto":
        backend = "mlx" if (_is_mlx_available() and method != "dpo") else "torch"
    if backend == "mlx" and not _is_mlx_available():
        raise ValueError("MLX is not available on this machine; use backend 'torch'.")
    qlora_mlx = backend == "mlx" and m["format"] == "mlx" and method in ("lora", "qlora", "dora")
    if not m["editable"] and not qlora_mlx:
        if m.get("convertible"):  # GGUF / quantized MLX: dequantize into the cache first
            m = modelio.require_editable(p["model_id"], ctx)
        elif m["format"] == "gguf":
            raise ValueError(f"'{m['name']}' is a GGUF file that cannot be converted. {m.get('conversion_note') or m.get('notes') or ''}")
        else:
            raise ValueError(f"Model '{m['name']}' is quantized and cannot be converted: {m.get('conversion_note') or ''}")

    ctx.progress(0.01, "Loading dataset")
    fmt, rows = load_dataset_rows(p["dataset"], p["dataset_format"])
    ctx.log(f"Dataset format: {fmt}; {len(rows)} examples; backend: {backend}")
    out = modelio.prepare_output(p["output_name"])
    try:
        res = (run_mlx if backend == "mlx" else run_torch)(ctx, p, m, out, fmt, rows)
    except BaseException:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        raise
    body = (f"## Modification: fine-tuning\n\n- Method: `{method}` ({backend} backend)\n"
            f"- Dataset: `{p['dataset']}` ({fmt}, {len(rows)} examples)\n"
            f"- LoRA rank {p['rank']}, alpha {p['alpha']}, dropout {p['dropout']}; lr {p['learning_rate']}; "
            f"epochs {p['epochs']}\n- Merged into base weights: {bool(p.get('fuse', True))}")
    modelio.write_model_card(out, out.name, m["name"], body, ["fine-tuning", method])
    return res
