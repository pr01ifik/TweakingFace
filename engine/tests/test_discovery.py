import json
from pathlib import Path

from tweakingface_engine import discovery, settings

from helpers import write_gguf, write_tiny_hf


def names(models):
    return {m["name"]: m for m in models}


def test_ollama(fake_home):
    root = fake_home / ".ollama" / "models"
    blob = root / "blobs" / "sha256-abc123"
    write_gguf(blob, name="Llama 3 8B", ftype=15)
    mf = root / "manifests" / "registry.ollama.ai" / "library" / "llama3" / "8b"
    mf.parent.mkdir(parents=True)
    mf.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc123", "size": 10},
        {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:zzz"}]}))
    ms = [m for m in discovery.discover_ollama() if m["source"] == "ollama"]
    m = names(ms)["llama3:8b"]
    assert m["format"] == "gguf" and m["editable"] is False
    assert m["quantization"] == "Q4_K_M" and m["architecture"] == "llama"
    assert m["path"].endswith("sha256-abc123") and m["notes"]


def test_lmstudio(fake_home):
    root = fake_home / ".lmstudio" / "models"
    write_gguf(root / "pub" / "tiny-GGUF" / "tiny-Q4_K_M.gguf", name="Tiny")
    write_tiny_hf(root / "other" / "Tiny-3B-Instruct")
    write_tiny_hf(root / "mlx-community" / "Tiny-3B-4bit", quant=True)
    write_tiny_hf(root / "mlx-community" / "Tiny-3B-bf16")
    ms = names(discovery.discover_lmstudio())
    assert ms["pub/tiny-GGUF"]["format"] == "gguf"
    assert ms["other/Tiny-3B-Instruct"]["format"] == "safetensors" and ms["other/Tiny-3B-Instruct"]["editable"]
    assert ms["other/Tiny-3B-Instruct"]["parameters"] == "3B"
    q = ms["mlx-community/Tiny-3B-4bit"]
    assert q["format"] == "mlx" and q["quantization"] == "4bit" and not q["editable"]
    assert ms["mlx-community/Tiny-3B-bf16"]["format"] == "mlx" and ms["mlx-community/Tiny-3B-bf16"]["editable"]


def test_huggingface_cache(fake_home):
    snap = fake_home / ".cache" / "huggingface" / "hub" / "models--org--My-Model-1B" / "snapshots" / "abc"
    write_tiny_hf(snap)
    (snap.parent.parent / "refs").mkdir()
    (snap.parent.parent / "refs" / "main").write_text("abc")
    ms = names(discovery.discover_huggingface())
    assert "org/My-Model-1B" in ms
    assert ms["org/My-Model-1B"]["source"] == "huggingface"
    assert ms["org/My-Model-1B"]["architecture"] == "LlamaForCausalLM"


def test_tweakingface_local_import_delete_and_ids(fake_home):
    out = settings.output_dir()
    write_tiny_hf(out / "my-out")
    ms = discovery.list_models(True)
    mine = [m for m in ms if m["source"] == "tweakingface"]
    assert len(mine) == 1 and len(mine[0]["id"]) == 12
    # stable id
    assert discovery.make_id(mine[0]["path"]) == mine[0]["id"]
    # import local
    ext = fake_home / "elsewhere" / "ext-model"
    write_tiny_hf(ext)
    imp = discovery.import_path(str(ext))
    assert imp["source"] == "local"
    assert any(m["id"] == imp["id"] for m in discovery.list_models(True))
    # delete only tweakingface
    try:
        discovery.delete_model(imp["id"])
        assert False
    except PermissionError:
        pass
    discovery.delete_model(mine[0]["id"])
    assert not (out / "my-out").exists()


def test_source_candidates_from_gguf(fake_home):
    root = fake_home / ".lmstudio" / "models"
    write_gguf(root / "pub" / "Foo-7B-GGUF" / "foo.gguf", name="Foo 7B", base=("Foo 7B", "acme/Foo-7B"))
    m = names(discovery.list_models(True))["pub/Foo-7B-GGUF"]
    c = discovery.source_candidates(m["id"])
    assert c[0] == "acme/Foo-7B"
