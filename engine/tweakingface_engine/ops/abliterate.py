"""Abliteration (Arditi et al. 2024): remove the 'refusal direction' from the weights.

Pure math helpers (refusal_direction, orthogonalize_*) are separate so they can be unit-tested.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .. import settings
from ..utils import datasets_io, modelio


# ---------------------------------------------------------------- math

def refusal_direction(mean_harmful: torch.Tensor, mean_harmless: torch.Tensor) -> torch.Tensor:
    d = mean_harmful.float() - mean_harmless.float()
    return d / d.norm().clamp_min(1e-8)


def orthogonalize_out(W: torch.Tensor, r: torch.Tensor, scale: float = 1.0,
                      norm_preserving: bool = False) -> torch.Tensor:
    """W has shape [d_model, d_in] (o_proj / down_proj, torch Linear layout): the output lives in the
    residual stream. W <- W - scale * r r^T W. With norm_preserving, each column (a vector living in the
    residual space) is rescaled to its original norm."""
    Wf = W.float()
    r = r.float().to(Wf.device)
    new = Wf - scale * torch.outer(r, r @ Wf)
    if norm_preserving:
        old_n = Wf.norm(dim=0, keepdim=True)
        new_n = new.norm(dim=0, keepdim=True).clamp_min(1e-8)
        new = new * (old_n / new_n)
    return new.to(W.dtype)


def orthogonalize_embed(E: torch.Tensor, r: torch.Tensor, scale: float = 1.0,
                        norm_preserving: bool = False) -> torch.Tensor:
    """E has shape [vocab, d_model]: each row is a residual-space vector. E <- E - scale * (E r) r^T."""
    Ef = E.float()
    r = r.float().to(Ef.device)
    new = Ef - scale * torch.outer(Ef @ r, r)
    if norm_preserving:
        old_n = Ef.norm(dim=1, keepdim=True)
        new_n = new.norm(dim=1, keepdim=True).clamp_min(1e-8)
        new = new * (old_n / new_n)
    return new.to(E.dtype)


def orthogonalize_bias(b: torch.Tensor, r: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    bf = b.float()
    r = r.float().to(bf.device)
    return (bf - scale * r * (r @ bf)).to(b.dtype)


def separation_score(h_fit: torch.Tensor, hl_fit: torch.Tensor,
                     h_eval: torch.Tensor, hl_eval: torch.Tensor) -> float:
    """Direction fit on (h_fit, hl_fit); score = d' of projections on held-out samples."""
    r = refusal_direction(h_fit.mean(0), hl_fit.mean(0))
    a, b = h_eval.float() @ r, hl_eval.float() @ r
    pooled = ((a.var(unbiased=False) + b.var(unbiased=False)) / 2).sqrt().clamp_min(1e-6)
    return float((a.mean() - b.mean()).abs() / pooled)


def candidate_layers(n_layers: int, lo: float = 0.4, hi: float = 0.8, max_candidates: int = 12) -> List[int]:
    a, b = int(n_layers * lo), max(int(n_layers * lo), min(n_layers - 1, int(n_layers * hi)))
    layers = list(range(a, b + 1))
    if len(layers) > max_candidates:
        step = len(layers) / max_candidates
        layers = sorted({layers[int(i * step)] for i in range(max_candidates)})
    return layers


# ---------------------------------------------------------------- model plumbing

def _prompt_ids(tok, text: str, max_len: int = 256) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True)
    except Exception:
        return text


@torch.no_grad()
def collect_activations(ctx, model, tok, prompts: List[str], device: str, stage: str,
                        p0: float, p1: float, batch_size: int = 4) -> torch.Tensor:
    """Returns [n_prompts, n_layers, d_model]: residual stream entering each decoder layer
    (hidden_states[0..L-1]) at the last prompt token (end of the chat template)."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = [_prompt_ids(tok, t) for t in prompts]
    outs = []
    for i in range(0, len(texts), batch_size):
        ctx.check_cancel()
        batch = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                    max_length=384, add_special_tokens=False).to(device)
        res = model(**batch, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states[:-1]  # drop final (normed) state -> L entries
        last = torch.stack([h[:, -1, :].float().cpu() for h in hs], dim=1)
        outs.append(last)
        ctx.progress(p0 + (p1 - p0) * min(1.0, (i + batch_size) / len(texts)), stage)
    return torch.cat(outs, 0)


def _find_modules(model, suffix: str):
    return [(n, m) for n, m in model.named_modules() if n.endswith("." + suffix) or n == suffix]


def apply_abliteration(model, r: torch.Tensor, scale: float, norm_preserving: bool,
                       targets: List[str], log) -> int:
    count = 0
    r_dev = r
    with torch.no_grad():
        if "embed" in targets:
            emb = model.get_input_embeddings()
            emb.weight.data = orthogonalize_embed(emb.weight.data, r_dev, scale, norm_preserving)
            count += 1
            if getattr(model.config, "tie_word_embeddings", False):
                log("Note: embeddings are tied with lm_head; the output head is modified as well.")
        for tgt in ("o_proj", "down_proj"):
            if tgt not in targets:
                continue
            mods = _find_modules(model, tgt)
            if not mods:
                log(f"Warning: no '{tgt}' modules found in this architecture; skipped.")
            for name, m in mods:
                if not hasattr(m, "weight") or m.weight.ndim != 2 or m.weight.shape[0] != r.shape[0]:
                    continue
                m.weight.data = orthogonalize_out(m.weight.data, r_dev, scale, norm_preserving)
                if getattr(m, "bias", None) is not None:
                    m.bias.data = orthogonalize_bias(m.bias.data, r_dev, scale)
                count += 1
    return count


# ---------------------------------------------------------------- job

def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = modelio.require_editable(p["model_id"], ctx)
    targets = list(p.get("targets") or ["embed", "o_proj", "down_proj"])
    bad = [t for t in targets if t not in ("embed", "o_proj", "down_proj")]
    if bad:
        raise ValueError(f"Unknown target(s): {bad}")
    out = modelio.prepare_output(p["output_name"])
    device = modelio.device()
    dtype = modelio.torch_dtype(p.get("dtype", "bfloat16"))
    n = max(4, int(p.get("n_samples", 128)))
    scale = float(p.get("scale", 1.0))

    ctx.progress(0.01, "Loading datasets")
    harmful = datasets_io.load_prompts(p["harmful_dataset"], n)
    harmless = datasets_io.load_prompts(p["harmless_dataset"], n)
    k = min(len(harmful), len(harmless))
    harmful, harmless = harmful[:k], harmless[:k]
    ctx.log(f"{k} harmful + {k} harmless prompts; device={device}")
    ctx.check_cancel()

    ctx.progress(0.05, "Loading model")
    tok = AutoTokenizer.from_pretrained(m["path"])
    model = AutoModelForCausalLM.from_pretrained(m["path"], dtype=dtype, low_cpu_mem_usage=True)
    model.eval()
    model.to(device)

    acts_h = collect_activations(ctx, model, tok, harmful, device, "Activations (harmful)", 0.15, 0.40)
    acts_hl = collect_activations(ctx, model, tok, harmless, device, "Activations (harmless)", 0.40, 0.65)
    n_layers = acts_h.shape[1]

    scores: Dict[int, float] = {}
    layer = p.get("layer")
    if layer is None:
        ctx.progress(0.66, "Selecting best layer")
        half = k // 2
        for l in candidate_layers(n_layers):
            if k >= 8:
                s = separation_score(acts_h[:half, l], acts_hl[:half, l], acts_h[half:, l], acts_hl[half:, l])
            else:
                s = separation_score(acts_h[:, l], acts_hl[:, l], acts_h[:, l], acts_hl[:, l])
            scores[l] = s
            ctx.log(f"layer {l}: separation score {s:.3f}")
        if scores:
            layer = max(scores, key=lambda x: scores[x])
        else:
            layer = int(n_layers * float(p.get("layer_fraction", 0.6)))
    layer = int(max(0, min(n_layers - 1, layer)))
    ctx.log(f"Using layer {layer} of {n_layers}")
    r = refusal_direction(acts_h[:, layer].mean(0), acts_hl[:, layer].mean(0)).to(device)

    ctx.progress(0.72, "Orthogonalizing weights")
    npres = p.get("method") == "norm_preserving"
    modified = apply_abliteration(model, r, scale, npres, targets, ctx.log)
    if modified == 0:
        raise RuntimeError("No weight matrices were modified (unsupported architecture?).")
    ctx.log(f"Modified {modified} weight matrices")
    ctx.check_cancel()

    ctx.progress(0.85, "Saving model")
    model.to("cpu")
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out)
    modelio.copy_side_files(m["path"], out, skip=("config.json",))
    body = (
        "## Modification: abliteration\n\n"
        "Refusal direction removed from the weights following *Refusal in Language Models Is Mediated "
        "by a Single Direction* (Arditi et al., 2024).\n\n"
        f"- Method: `{p.get('method')}`  (scale {scale})\n"
        f"- Layer used: {layer} / {n_layers}\n"
        f"- Targets: {', '.join(targets)}\n"
        f"- Harmful prompts: `{p['harmful_dataset']}`; harmless prompts: `{p['harmless_dataset']}` ({k} each)\n"
        f"- Weights dtype: {p.get('dtype')}\n\n"
        "This model has reduced refusal behaviour. You are responsible for how you use it.")
    modelio.write_model_card(out, out.name, m["name"], body, ["abliteration"])
    return {"output_path": str(out), "layer": layer, "n_layers": n_layers,
            "layer_scores": {str(a): b for a, b in scores.items()}, "modified_matrices": modified}
