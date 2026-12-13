"""Layer pruning by angular distance (Gromov et al. 2024, 'The Unreasonable Ineffectiveness of the Deeper Layers')."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..utils import modelio

SHARD_BYTES = 4 * 1024 ** 3
_LAYER_RE = re.compile(r"^(.*?\blayers\.)(\d+)(\..*)$")

BUILTIN_TEXT = [
    "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the distant mountains.",
    "In 1969, humans landed on the Moon for the first time, an achievement that required the work of thousands of engineers.",
    "To make a good sourdough bread you need flour, water, salt and a healthy starter that has been fed regularly.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "The mitochondria is the organelle responsible for producing most of the chemical energy needed by the cell.",
    "Le gouvernement a annoncé hier un nouveau plan pour réduire les émissions de carbone d'ici à 2030.",
    "Una de las ventajas de aprender un idioma nuevo es que se abre una ventana a otra cultura y otra forma de pensar.",
    "Quantum computers use qubits, which can exist in superpositions of states, to solve certain problems faster.",
    "Dear customer, we are writing to inform you that your order has been shipped and will arrive within five days.",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen as a by-product.",
    "The stock market closed higher on Tuesday as investors reacted to better-than-expected earnings reports.",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who knew every secret of the tides.",
    "A binary search tree keeps its keys in sorted order, allowing lookups, insertions and deletions in logarithmic time.",
    "Climate change is increasing the frequency of extreme weather events such as floods, droughts and heat waves.",
    "Ingredients: two cups of flour, one teaspoon of baking soda, a pinch of salt, three eggs and a cup of sugar.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War and established principles of state sovereignty.",
]


# ---------------------------------------------------------------- pure helpers

def renumber_keys(names: Sequence[str], removed: Sequence[int]) -> Dict[str, Optional[str]]:
    """Map old tensor name -> new tensor name (None if the tensor belongs to a removed layer)."""
    rem = sorted(set(removed))
    out: Dict[str, Optional[str]] = {}
    for n in names:
        m = _LAYER_RE.match(n)
        if not m:
            out[n] = n
            continue
        idx = int(m.group(2))
        if idx in rem:
            out[n] = None
        else:
            shift = sum(1 for r in rem if r < idx)
            out[n] = f"{m.group(1)}{idx - shift}{m.group(3)}"
    return out


def angular_distances(hs: Sequence[torch.Tensor], n: int) -> Dict[int, float]:
    """hs: list of [tokens, d] per layer boundary (len L+1). d(l) = mean angle between h_l and h_{l+n} / pi."""
    res: Dict[int, float] = {}
    L = len(hs) - 1
    for l in range(0, L - n):  # never include the last layer in a block
        a, b = hs[l].float(), hs[l + n].float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
        res[l] = float((torch.arccos(cos) / torch.pi).mean())
    return res


def best_block(dists: Dict[int, float], n: int) -> List[int]:
    start = min(dists, key=lambda k: dists[k])
    return list(range(start, start + n))


def prune_config(cfg: dict, removed: Sequence[int]) -> dict:
    cfg = json.loads(json.dumps(cfg))
    rem = set(removed)
    tgt = cfg.get("text_config", cfg)
    tgt["num_hidden_layers"] = tgt["num_hidden_layers"] - len(rem)
    if isinstance(tgt.get("layer_types"), list):
        tgt["layer_types"] = [t for i, t in enumerate(tgt["layer_types"]) if i not in rem]
    if isinstance(tgt.get("max_window_layers"), int):
        tgt["max_window_layers"] = min(tgt["max_window_layers"], tgt["num_hidden_layers"])
    return cfg


def _calibration_texts(n: int) -> List[str]:
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.split()) > 40][:n]
        if len(texts) >= n // 2:
            return texts
    except Exception:
        pass
    return [BUILTIN_TEXT[i % len(BUILTIN_TEXT)] for i in range(n)]


# ---------------------------------------------------------------- job

@torch.no_grad()
def _auto_layers(ctx, path: str, n: int, n_samples: int) -> List[int]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = modelio.device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    texts = _calibration_texts(n_samples)
    sums: Optional[List[float]] = None
    acc: Dict[int, float] = {}
    count = 0
    for i, t in enumerate(texts):
        ctx.check_cancel()
        enc = tok(t, return_tensors="pt", truncation=True, max_length=256).to(device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        hs = [h[0].float().cpu() for h in hs]
        d = angular_distances(hs, n)
        for k, v in d.items():
            acc[k] = acc.get(k, 0.0) + v
        count += 1
        ctx.progress(0.05 + 0.4 * (i + 1) / len(texts), f"Calibration ({i + 1}/{len(texts)})")
    del model
    avg = {k: v / count for k, v in acc.items()}
    if not avg:
        raise RuntimeError("Cannot select layers: model too shallow for this n_layers.")
    block = best_block(avg, n)
    ctx.log(f"Angular distances (avg): " + ", ".join(f"{k}:{v:.3f}" for k, v in sorted(avg.items())))
    ctx.log(f"Selected layers to remove: {block}")
    return block


def prune_weights(ctx, src_dir: str, out: Path, removed: Sequence[int], p0: float = 0.5, p1: float = 0.95) -> Dict[str, str]:
    wm = modelio.weight_map(src_dir)
    mapping = renumber_keys(list(wm.keys()), removed)
    by_shard: Dict[str, List[str]] = {}
    for n, s in wm.items():
        if mapping[n] is not None:
            by_shard.setdefault(s, []).append(n)
    cur: Dict[str, torch.Tensor] = {}
    cur_bytes, idx, files, total = 0, 0, [], 0
    new_map: Dict[str, str] = {}

    def flush():
        nonlocal cur, cur_bytes, idx
        if not cur:
            return
        fn = f"model-{idx + 1:05d}.safetensors"
        save_file(cur, str(out / fn), metadata={"format": "pt"})
        for k in cur:
            new_map[k] = fn
        files.append(fn)
        idx += 1
        cur, cur_bytes = {}, 0

    shards = sorted(by_shard)
    for si, shard in enumerate(shards):
        with safe_open(str(Path(src_dir) / shard), "pt") as f:
            for name in by_shard[shard]:
                ctx.check_cancel()
                t = f.get_tensor(name)
                cur[mapping[name]] = t.contiguous()
                sz = t.numel() * t.element_size()
                cur_bytes += sz
                total += sz
                if cur_bytes >= SHARD_BYTES:
                    flush()
        ctx.progress(p0 + (p1 - p0) * (si + 1) / len(shards), f"Writing weights ({si + 1}/{len(shards)})")
    flush()
    n = len(files)
    if n == 1:
        (out / files[0]).rename(out / "model.safetensors")
    else:
        ren = {}
        for j, fn in enumerate(files):
            nf = f"model-{j + 1:05d}-of-{n:05d}.safetensors"
            (out / fn).rename(out / nf)
            ren[fn] = nf
        modelio.write_index(out, {k: ren[v] for k, v in new_map.items()}, total)
    return new_map


def run(ctx, p: Dict[str, Any]) -> Dict[str, Any]:
    m = modelio.require_editable(p["model_id"], ctx)
    cfg = modelio.load_config(m["path"])
    tcfg = cfg.get("text_config", cfg)
    L = int(tcfg["num_hidden_layers"])
    layers = p.get("layers")
    if layers:
        removed = sorted({int(x) for x in layers})
    else:
        n = int(p.get("n_layers", 4))
        if n < 1 or n >= L - 1:
            raise ValueError(f"n_layers must be between 1 and {L - 2} for a {L}-layer model.")
        ctx.progress(0.03, "Analyzing layers")
        removed = _auto_layers(ctx, m["path"], n, int(p.get("calibration_samples", 64)))
    if any(x < 0 or x >= L for x in removed):
        raise ValueError(f"Layer indices must be in [0, {L - 1}].")
    if len(removed) >= L:
        raise ValueError("Cannot remove all layers.")
    out = modelio.prepare_output(p["output_name"])
    ctx.progress(0.5, "Rewriting weights")
    prune_weights(ctx, m["path"], out, removed)
    modelio.copy_side_files(m["path"], out, skip=("config.json",))
    (out / "config.json").write_text(json.dumps(prune_config(cfg, removed), indent=2))
    body = (f"## Modification: layer pruning\n\nRemoved {len(removed)} decoder layers {removed} "
            f"({L} -> {L - len(removed)}), chosen by minimal angular distance between hidden states "
            "(Gromov et al., 2024). Quality may drop; a short healing fine-tune is recommended.")
    modelio.write_model_card(out, out.name, m["name"], body, ["pruning"])
    return {"output_path": str(out), "removed_layers": removed, "num_hidden_layers": L - len(removed)}
