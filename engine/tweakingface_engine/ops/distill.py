"""Knowledge distillation: KL(teacher || student) at temperature T + cross-entropy (torch)."""
from __future__ import annotations

import random
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from ..utils import datasets_io, modelio


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor,
                 temperature: float, alpha: float) -> torch.Tensor:
    """alpha * T^2 * KL(teacher_T || student_T) + (1-alpha) * CE(student, labels). labels: -100 = ignore.
    Logits are [B, S, V] and already shifted/aligned with labels."""
    V = min(student_logits.shape[-1], teacher_logits.shape[-1])
    s, t = student_logits[..., :V].float(), teacher_logits[..., :V].float()
    mask = labels != -100
    if mask.sum() == 0:
        return s.sum() * 0.0
    s_m, t_m = s[mask], t[mask]
    kl = F.kl_div(F.log_softmax(s_m / temperature, dim=-1), F.softmax(t_m / temperature, dim=-1),
                  reduction="batchmean") * (temperature ** 2)
    ce = F.cross_entropy(s_m, labels[mask])
    return alpha * kl + (1 - alpha) * ce


def _texts(spec: str, tok, limit: int = 20000) -> List[str]:
    recs = datasets_io.load_records(spec, limit=limit)
    out: List[str] = []
    for r in recs:
        if isinstance(r.get("messages"), list):
            try:
                out.append(tok.apply_chat_template(r["messages"], tokenize=False))
                continue
            except Exception:
                out.append("\n".join(str(m.get("content", "")) for m in r["messages"]))
                continue
        if "instruction" in r:
            q = r["instruction"] + (("\n" + r["input"]) if r.get("input") else "")
            a = r.get("output", r.get("response", ""))
            try:
                out.append(tok.apply_chat_template([{"role": "user", "content": q},
                                                    {"role": "assistant", "content": a}], tokenize=False))
            except Exception:
                out.append(f"{q}\n{a}")
            continue
        t = r.get("text") or r.get("prompt")
        if t:
            out.append(str(t))
    if not out:
        raise RuntimeError("Distillation dataset has no usable text.")
    return out


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    teacher_m = modelio.require_editable(p["teacher_id"], ctx)
    student_m = modelio.require_editable(p["student_id"], ctx)
    device = modelio.device()
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    T, alpha = float(p["temperature"]), float(p["alpha"])
    steps = int(p["max_steps"])
    out = modelio.prepare_output(p["output_name"])
    try:
        ctx.progress(0.01, "Loading tokenizers")
        tok_t = AutoTokenizer.from_pretrained(teacher_m["path"])
        tok_s = AutoTokenizer.from_pretrained(student_m["path"])
        vt, vs = tok_t.get_vocab(), tok_s.get_vocab()
        probe = "The quick brown fox, 12345. Привет! 你好"
        if tok_t(probe)["input_ids"] != tok_s(probe)["input_ids"] or (len(vt) != len(vs) and
                                                                      any(vs.get(k) != v for k, v in list(vt.items())[:2000])):
            raise ValueError("Teacher and student must share the same tokenizer (token ids differ).")
        if tok_s.pad_token is None:
            tok_s.pad_token = tok_s.eos_token
        texts = _texts(p["dataset"], tok_s)
        ctx.log(f"{len(texts)} training texts")

        ctx.progress(0.05, "Loading teacher")
        teacher = AutoModelForCausalLM.from_pretrained(teacher_m["path"], dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
        ctx.progress(0.12, "Loading student")
        student = AutoModelForCausalLM.from_pretrained(student_m["path"], dtype=dtype, low_cpu_mem_usage=True).to(device)
        if p.get("lora", True):
            from peft import LoraConfig, get_peft_model
            student = get_peft_model(student, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                         target_modules="all-linear", task_type="CAUSAL_LM"))
        student.train()
        params = [q for q in student.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=float(p["learning_rate"]))
        rng = random.Random(0)
        order = list(range(len(texts)))
        rng.shuffle(order)
        max_len = 384
        for step in range(steps):
            ctx.check_cancel()
            text = texts[order[step % len(order)]]
            enc = tok_s(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            with torch.no_grad():
                t_logits = teacher(**enc, use_cache=False).logits[:, :-1]
            s_logits = student(**enc, use_cache=False).logits[:, :-1]
            labels = ids[:, 1:].clone()
            loss = distill_loss(s_logits, t_logits.to(s_logits.device), labels, T, alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 5 == 0:
                ctx.log(f"step {step + 1}/{steps}: loss {loss.item():.4f}")
            ctx.progress(0.15 + 0.78 * (step + 1) / steps, f"Distilling step {step + 1}/{steps}")
        del teacher
        ctx.progress(0.94, "Saving")
        if p.get("lora", True):
            student = student.merge_and_unload()
        student.eval().to("cpu").save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        tok_s.save_pretrained(out)
        modelio.write_model_card(
            out, out.name, student_m["name"],
            f"## Modification: knowledge distillation\n\n- Teacher: `{teacher_m['name']}`\n"
            f"- Student: `{student_m['name']}` (LoRA: {bool(p.get('lora', True))})\n"
            f"- Temperature {T}, alpha {alpha}, {steps} steps, lr {p['learning_rate']}\n"
            f"- Dataset: `{p['dataset']}`", ["distillation"])
        return {"output_path": str(out), "steps": steps}
    except BaseException:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        raise
