import json

import torch
from safetensors.torch import load_file

from tweakingface_engine import discovery
from tweakingface_engine.jobs import JobContext, JobManager
from tweakingface_engine.ops import merge
from tweakingface_engine.ops.merge import merge_tensors, slerp

from helpers import write_tiny_hf


def test_linear():
    a, b = torch.ones(4), torch.full((4,), 3.0)
    out = merge_tensors("linear", [a, b], [1.0, 1.0])
    assert torch.allclose(out, torch.full((4,), 2.0))
    out = merge_tensors("linear", [a, b], [3.0, 1.0])
    assert torch.allclose(out, torch.full((4,), 1.5))


def test_slerp_endpoints_and_orthogonal():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    assert torch.allclose(slerp(0.0, a, b), a, atol=1e-6)
    assert torch.allclose(slerp(1.0, a, b), b, atol=1e-6)
    mid = slerp(0.5, a, b)
    assert torch.allclose(mid.norm(), torch.tensor(1.0), atol=1e-5)  # stays on the arc
    assert torch.allclose(mid, torch.tensor([0.7071, 0.7071]), atol=1e-3)


def test_task_arithmetic():
    base = torch.zeros(3)
    a, b = torch.tensor([1.0, 0, 0]), torch.tensor([0, 2.0, 0])
    out = merge_tensors("task_arithmetic", [a, b], [1.0, 0.5], base=base)
    assert torch.allclose(out, torch.tensor([1.0, 1.0, 0.0]))


def test_ties_sign_election():
    base = torch.zeros(3)
    a = torch.tensor([1.0, 1.0, 0.0])
    b = torch.tensor([-0.2, 1.0, 0.0])
    c = torch.tensor([-0.3, 1.0, 0.0])
    out = merge_tensors("ties", [a, b, c], [1.0, 1.0, 1.0], base=base, density=1.0)
    # coord 0: sum = 0.5 (>0) -> only a agrees -> 1.0 ; coord 1: mean 1.0
    assert torch.allclose(out, torch.tensor([1.0, 1.0, 0.0]))


def test_ties_trim_and_dare():
    base = torch.zeros(10)
    a = torch.arange(1.0, 11.0)
    out = merge_tensors("ties", [a, a], [1.0, 1.0], base=base, density=0.2)
    assert (out != 0).sum() == 2  # top-20% kept
    d = merge_tensors("dare_ties", [a], [1.0], base=base, density=0.5, seed=1)
    kept = d != 0
    assert torch.allclose(d[kept], a[kept] * 2)  # rescaled by 1/density


def test_merge_job_end_to_end(fake_home):
    from tweakingface_engine import settings
    src = fake_home / "m"
    ta = write_tiny_hf(src / "a", seed=1)
    tb = write_tiny_hf(src / "b", seed=2)
    ia, ib = discovery.import_path(str(src / "a")), discovery.import_path(str(src / "b"))
    mgr = JobManager()
    job = mgr.submit("merge", {})
    ctx = mgr.ctxs[job["id"]]
    res = merge.run(ctx, {"models": [{"model_id": ia["id"], "weight": 1}, {"model_id": ib["id"], "weight": 1}],
                          "base_model_id": None, "method": "linear", "t": 0.5, "density": 0.5, "output_name": "merged"})
    out = load_file(res["output_path"] + "/model.safetensors")
    k = "model.layers.2.mlp.down_proj.weight"
    assert torch.allclose(out[k], (ta[k] + tb[k]) / 2, atol=1e-6)
    assert (settings.output_dir() / "merged" / "config.json").exists()
    assert (settings.output_dir() / "merged" / "tokenizer.json").exists()


def test_merge_rejects_shape_mismatch(fake_home):
    src = fake_home / "m"
    write_tiny_hf(src / "a", hidden=8)
    write_tiny_hf(src / "b", hidden=16)
    ia, ib = discovery.import_path(str(src / "a")), discovery.import_path(str(src / "b"))
    mgr = JobManager()
    ctx = mgr.ctxs[mgr.submit("merge", {})["id"]]
    import pytest
    with pytest.raises(ValueError, match="Shape mismatch"):
        merge.run(ctx, {"models": [{"model_id": ia["id"], "weight": 1}, {"model_id": ib["id"], "weight": 1}],
                        "base_model_id": None, "method": "linear", "t": 0.5, "density": 0.5, "output_name": "bad"})
