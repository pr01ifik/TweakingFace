import json

import pytest
from fastapi.testclient import TestClient

from tweakingface_engine import discovery
from tweakingface_engine.jobs import JobManager
from tweakingface_engine.ops import abliterate, merge
from tweakingface_engine.server import create_app
from tweakingface_engine.utils import dequant

from helpers import write_gguf, write_tiny_hf


def _ctx():
    mgr = JobManager()
    return mgr.ctxs[mgr.submit("x", {})["id"]]


def test_gguf_supported_arch_is_convertible(fake_home):
    g = fake_home / "g" / "tiny-Q4_K_M.gguf"
    write_gguf(g, arch="llama", ftype=15)
    m = discovery.import_path(str(g))
    assert m["format"] == "gguf" and m["source"] == "local" and m["editable"] is False
    assert m["convertible"] is True
    assert "Q4_K_M" in m["conversion_note"] and "dequantized" in m["conversion_note"]


def test_gguf_unsupported_arch_not_convertible(fake_home):
    g = fake_home / "g" / "weird.gguf"
    write_gguf(g, arch="totally_unknown_arch")
    m = discovery.import_path(str(g))
    assert m["convertible"] is False
    assert "totally_unknown_arch" in m["conversion_note"] and "Model Search" in m["conversion_note"]


def test_quantized_mlx_convertible_and_editable_unchanged(fake_home):
    write_tiny_hf(fake_home / "q", quant=True)
    write_tiny_hf(fake_home / "full")
    mq = discovery.import_path(str(fake_home / "q"))
    mf = discovery.import_path(str(fake_home / "full"))
    assert mq["editable"] is False and mq["convertible"] is True and "dequantized" in mq["conversion_note"]
    assert mf["editable"] is True and mf["convertible"] is False and mf["conversion_note"] is None


def test_mxfp4_not_convertible(fake_home):
    d = fake_home / "mx"
    write_tiny_hf(d, quant=True)
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    (d / "config.json").write_text(json.dumps(cfg))
    m = discovery.import_path(str(d))
    assert m["convertible"] is False and "MXFP4" in m["conversion_note"] and "Model Search" in m["conversion_note"]


def test_import_errors_and_get_model(fake_home):
    with TestClient(create_app()) as c:
        assert c.post("/models/import", json={"path": str(fake_home / "nope")}).status_code == 400
        txt = fake_home / "a.txt"
        txt.write_text("x")
        assert c.post("/models/import", json={"path": str(txt)}).status_code == 400
        g = fake_home / "one.gguf"
        write_gguf(g)
        mid = c.post("/models/import", json={"path": str(g)}).json()["id"]
        listed = [m for m in c.get("/models").json() if m["id"] == mid]
        assert listed and listed[0]["source"] == "local" and listed[0]["format"] == "gguf"
        one = c.get(f"/models/{mid}")
        assert one.status_code == 200 and one.json()["id"] == mid and "convertible" in one.json()
        assert c.get("/models/doesnotexist").status_code == 404


def _fake_converter(calls):
    def conv(ctx, src, tmp, dtype):
        calls.append((str(src), dtype))
        write_tiny_hf(tmp, seed=3)
    return conv


def test_cache_and_marker_logic(fake_home, monkeypatch):
    write_tiny_hf(fake_home / "q", quant=True)
    m = discovery.import_path(str(fake_home / "q"))
    calls = []
    monkeypatch.setattr(dequant, "_convert_mlx", _fake_converter(calls))
    ctx = _ctx()
    out = dequant.ensure_dequantized(ctx, m)
    assert out["editable"] is True and out["format"] == "mlx"
    d = dequant.cache_dir(m["id"])
    assert out["path"] == str(d) and (d / dequant.MARKER).exists() and len(calls) == 1
    dequant.ensure_dequantized(ctx, m)
    assert len(calls) == 1  # reused
    # incomplete cache (no marker) is rebuilt
    (d / dequant.MARKER).unlink()
    dequant.ensure_dequantized(ctx, m)
    assert len(calls) == 2


def test_failed_conversion_leaves_no_cache(fake_home, monkeypatch):
    write_tiny_hf(fake_home / "q", quant=True)
    m = discovery.import_path(str(fake_home / "q"))

    def boom(ctx, src, tmp, dtype):
        tmp.mkdir(parents=True)
        raise RuntimeError("boom")
    monkeypatch.setattr(dequant, "_convert_mlx", boom)
    with pytest.raises(RuntimeError):
        dequant.ensure_dequantized(_ctx(), m)
    assert not dequant.cache_dir(m["id"]).exists()
    assert not (dequant.cache_dir(m["id"]).parent / f"{m['id']}.partial").exists()


def test_disk_space_check(fake_home, monkeypatch):
    write_tiny_hf(fake_home / "q", quant=True)
    m = discovery.import_path(str(fake_home / "q"))
    monkeypatch.setattr(dequant, "_free_bytes", lambda p: 1000)
    monkeypatch.setattr(dequant, "_convert_mlx", _fake_converter([]))
    with pytest.raises(RuntimeError, match="Not enough free disk space"):
        dequant.ensure_dequantized(_ctx(), m)


def test_non_convertible_rejected(fake_home):
    g = fake_home / "w.gguf"
    write_gguf(g, arch="zzz")
    m = discovery.import_path(str(g))
    with pytest.raises(ValueError, match="cannot be edited or converted"):
        dequant.ensure_dequantized(_ctx(), m)


def test_job_uses_converter_once_then_cache(fake_home, monkeypatch):
    write_tiny_hf(fake_home / "q", quant=True)
    other = write_tiny_hf(fake_home / "f", seed=9)
    mq = discovery.import_path(str(fake_home / "q"))
    mf = discovery.import_path(str(fake_home / "f"))
    calls = []
    monkeypatch.setattr(dequant, "_convert_mlx", _fake_converter(calls))
    for name in ("m1", "m2"):
        res = merge.run(_ctx(), {"models": [{"model_id": mq["id"], "weight": 1}, {"model_id": mf["id"], "weight": 1}],
                                 "base_model_id": None, "method": "linear", "t": 0.5, "density": 0.5,
                                 "output_name": name})
        assert (__import__("pathlib").Path(res["output_path"]) / "model.safetensors").exists()
    assert len(calls) == 1


def test_real_gguf_roundtrip(fake_home):
    """Tiny random Llama -> GGUF (F32, via the gguf package writer) -> dequantize back; exact weights."""
    gguf = pytest.importorskip("gguf")
    import torch
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                      rms_norm_eps=1e-5, rope_theta=10000.0)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    ref = {k: v.float().clone() for k, v in model.state_dict().items() if not k.endswith("inv_freq")}
    path = fake_home / "g" / "tiny.gguf"
    path.parent.mkdir(parents=True)
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("tiny"); w.add_context_length(64); w.add_embedding_length(16); w.add_block_count(2)
    w.add_feed_forward_length(32); w.add_head_count(2); w.add_head_count_kv(2)
    w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(8); w.add_file_type(0); w.add_vocab_size(32)
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(29)])
    w.add_token_scores([0.0] * 32)
    w.add_token_types([2, 3, 3] + [1] * 29)
    w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
    tm = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, 2)
    for k, v in ref.items():
        name = tm.get_name(k[:-7])
        arr = v.numpy()
        if "q_proj" in k or "k_proj" in k:  # llama.cpp stores permuted q/k
            arr = arr.reshape(2, 2, arr.shape[0] // 2 // 2, *arr.shape[1:]).swapaxes(1, 2).reshape(arr.shape)
        w.add_tensor(name + ".weight", arr)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    m = discovery.import_path(str(path))
    assert m["convertible"] is True and m["architecture"] == "llama"
    out = dequant.ensure_dequantized(_ctx(), m, "float32")
    new = load_file(out["path"] + "/model.safetensors")
    assert set(ref) <= set(new)
    for k in ref:
        assert torch.allclose(ref[k], new[k], atol=1e-6), k
    assert (dequant.cache_dir(m["id"]) / "tokenizer.json").exists() or \
        (dequant.cache_dir(m["id"]) / "tokenizer_config.json").exists()
