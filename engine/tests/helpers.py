import json
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file


def write_gguf(path: Path, arch="llama", name="Tiny Test", ftype=15, base=None):
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [("general.architecture", 8, s(arch)), ("general.name", 8, s(name)),
           ("general.file_type", 4, struct.pack("<I", ftype)), ("general.size_label", 8, s("1B"))]
    if base:
        kvs.append(("general.base_model.0.name", 8, s(base[0])))
        kvs.append(("general.base_model.0.repo_url", 8, s(f"https://huggingface.co/{base[1]}")))
    body = b"".join(s(k) + struct.pack("<I", t) + v for k, t, v in kvs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kvs)) + body)


def write_tiny_hf(path: Path, n_layers=4, hidden=8, quant=False, seed=0, arch="LlamaForCausalLM"):
    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    t = {"model.embed_tokens.weight": torch.randn(16, hidden, generator=g),
         "model.norm.weight": torch.ones(hidden), "lm_head.weight": torch.randn(16, hidden, generator=g)}
    for i in range(n_layers):
        for nme, shp in [("self_attn.q_proj", (hidden, hidden)), ("self_attn.o_proj", (hidden, hidden)),
                         ("mlp.down_proj", (hidden, 2 * hidden)), ("mlp.up_proj", (2 * hidden, hidden)),
                         ("input_layernorm", (hidden,))]:
            t[f"model.layers.{i}.{nme}.weight"] = torch.randn(*shp, generator=g)
    save_file(t, str(path / "model.safetensors"), metadata={"format": "pt"})
    cfg = {"architectures": [arch], "model_type": "llama", "hidden_size": hidden,
           "num_hidden_layers": n_layers, "vocab_size": 16, "intermediate_size": 2 * hidden}
    if quant:
        cfg["quantization"] = {"bits": 4, "group_size": 64}
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "tokenizer.json").write_text("{}")
    return t
