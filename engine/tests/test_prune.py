import json

import torch
from safetensors.torch import load_file

from tweakingface_engine import discovery, settings
from tweakingface_engine.jobs import JobManager
from tweakingface_engine.ops import prune

from helpers import write_tiny_hf


def test_renumber_keys():
    names = ["model.embed_tokens.weight", "model.layers.0.a.weight", "model.layers.1.a.weight",
             "model.layers.2.a.weight", "model.layers.3.a.weight", "model.layers.4.mlp.b", "lm_head.weight"]
    m = prune.renumber_keys(names, [1, 2])
    assert m["model.layers.0.a.weight"] == "model.layers.0.a.weight"
    assert m["model.layers.1.a.weight"] is None and m["model.layers.2.a.weight"] is None
    assert m["model.layers.3.a.weight"] == "model.layers.1.a.weight"
    assert m["model.layers.4.mlp.b"] == "model.layers.2.mlp.b"
    assert m["lm_head.weight"] == "lm_head.weight" and m["model.embed_tokens.weight"] == "model.embed_tokens.weight"


def test_prune_config():
    cfg = {"num_hidden_layers": 6, "layer_types": list("abcdef")}
    out = prune.prune_config(cfg, [1, 4])
    assert out["num_hidden_layers"] == 4 and out["layer_types"] == list("acdf")


def test_angular_and_best_block():
    torch.manual_seed(0)
    base = torch.randn(10, 6)
    hs = [base, base * 1.0, base * 2.0, torch.randn(10, 6), torch.randn(10, 6), torch.randn(10, 6)]
    d = prune.angular_distances(hs, 1)
    assert d[0] < 1e-3 and d[1] < 1e-3
    assert prune.best_block(d, 2)[0] in (0, 1)
    assert 4 not in d  # last layer never included


def test_prune_job_explicit_layers(fake_home):
    t = write_tiny_hf(fake_home / "src", n_layers=4)
    m = discovery.import_path(str(fake_home / "src"))
    mgr = JobManager()
    ctx = mgr.ctxs[mgr.submit("prune", {})["id"]]
    res = prune.run(ctx, {"model_id": m["id"], "output_name": "pruned", "method": "layer_drop", "n_layers": 1,
                          "layers": [1], "calibration_samples": 2})
    out = settings.output_dir() / "pruned"
    w = load_file(str(out / "model.safetensors"))
    assert not any(k.startswith("model.layers.3.") for k in w)
    assert torch.equal(w["model.layers.1.mlp.down_proj.weight"], t["model.layers.2.mlp.down_proj.weight"])
    assert torch.equal(w["model.layers.2.mlp.down_proj.weight"], t["model.layers.3.mlp.down_proj.weight"])
    assert json.loads((out / "config.json").read_text())["num_hidden_layers"] == 3
    assert res["removed_layers"] == [1]
