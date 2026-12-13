import json
import time

import pytest
from fastapi.testclient import TestClient

from tweakingface_engine.server import create_app

from helpers import write_gguf, write_tiny_hf


@pytest.fixture
def client(fake_home):
    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["version"] == "1.0.0"
    assert d["device"] in ("mps", "cuda", "cpu")
    assert set(d["backends"]) == {"torch", "mlx", "llama_cpp", "ollama"}
    assert d["output_dir"].endswith("TweakingFace/models")


def test_settings_token_masked(client, fake_home):
    r = client.put("/settings", json={"hf_token": "hf_secret", "llama_cpp_dir": "/x"})
    assert r.status_code == 200
    assert r.json()["hf_token"] == "***"
    assert "hf_secret" not in client.get("/settings").text
    saved = json.loads((fake_home / "TweakingFace" / "settings.json").read_text())
    assert saved["hf_token"] == "hf_secret"
    # sending the mask back keeps the token
    client.put("/settings", json={"hf_token": "***"})
    assert client.get("/settings").json()["hf_token"] == "***"
    client.put("/settings", json={"hf_token": None})
    assert client.get("/settings").json()["hf_token"] is None


def test_models_and_import(client, fake_home):
    write_gguf(fake_home / ".lmstudio" / "models" / "p" / "r" / "m.gguf")
    ms = client.get("/models?refresh=true").json()
    assert len(ms) == 1
    m = ms[0]
    assert set(m) == {"id", "name", "source", "format", "path", "size_bytes", "architecture", "parameters",
                      "quantization", "editable", "notes", "convertible", "conversion_note"}
    assert client.get(f"/models/{m['id']}/source").json()["candidates"] is not None
    assert client.delete(f"/models/{m['id']}").status_code == 403
    write_tiny_hf(fake_home / "ext")
    r = client.post("/models/import", json={"path": str(fake_home / "ext")})
    assert r.status_code == 200 and r.json()["source"] == "local"
    r = client.post("/models/import", json={"path": str(fake_home / "nope")})
    assert r.status_code == 400 and isinstance(r.json()["detail"], str)


def test_job_errors_and_lifecycle(client, fake_home):
    assert client.post("/jobs/bogus", json={}).status_code == 404
    r = client.post("/jobs/abliterate", json={})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    r = client.post("/jobs/quantize", json={"model_id": "nope", "output_name": "x"})
    assert r.status_code == 404
    # a persona job with target=file runs quickly without heavy deps
    write_tiny_hf(fake_home / "ext")
    mid = client.post("/models/import", json={"path": str(fake_home / "ext")}).json()["id"]
    jid = client.post("/jobs/persona", json={"model_id": mid, "name": "pirate", "system_prompt": "Arr.",
                                              "parameters": {"temperature": 0.8}, "target": "file"}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    assert set(j) == {"id", "kind", "status", "progress", "stage", "logs", "result", "error", "created_at", "params"}
    assert j["result"]["output_path"].endswith("Modelfile")
    assert "SYSTEM" in open(j["result"]["output_path"]).read()
    assert any(x["id"] == jid for x in client.get("/jobs").json())
    # failing job reports an error string
    jid2 = client.post("/jobs/export", json={"model_id": mid, "target": "ollama"}).json()["job_id"]
    for _ in range(200):
        j2 = client.get(f"/jobs/{jid2}").json()
        if j2["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.1)
    assert j2["status"] == "failed" and isinstance(j2["error"], str)
    assert client.post("/jobs/zzz/cancel").status_code == 404


def test_chat_gguf_without_ollama_is_400(client, fake_home):
    write_gguf(fake_home / ".lmstudio" / "models" / "p" / "r" / "m.gguf")
    mid = client.get("/models?refresh=true").json()[0]["id"]
    r = client.post("/chat", json={"model_id": mid, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and "Ollama" in r.json()["detail"]
    r = client.post("/chat", json={"model_id": "nope", "messages": []})
    assert r.status_code == 404
