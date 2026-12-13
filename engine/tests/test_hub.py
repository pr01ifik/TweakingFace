from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from tweakingface_engine import hub
from tweakingface_engine.ops import download as dl

GB = 1_000_000_000


def test_format_params():
    assert hub.format_params(26.4e9) == "26.4B"
    assert hub.format_params(1.54e9) == "1.5B"
    assert hub.format_params(7.0e9) == "7B"
    assert hub.format_params(270e6) == "270M"
    assert hub.format_params(None) is None
    assert hub.parse_params_from_name("Qwen2.5-7B-Instruct") == "7B"
    assert hub.parse_params_from_name("Qwen3-30B-A3B-GGUF") == "30B"
    assert hub.parse_params_from_name("gemma-3-270m-it") == "270M"
    assert hub.parse_params_from_name("Qwen2.5-Instruct") is None


def test_quant_parsing():
    q = hub.parse_gguf_quant
    assert q("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf") == "Q4_K_M"
    assert q("model.IQ3_XXS.gguf") == "IQ3_XXS"
    assert q("Foo-7B-Q8_0-00001-of-00003.gguf") == "Q8_0"
    assert q("Q5_K_S/model-00001-of-00002.gguf") == "Q5_K_S"
    assert q("Foo-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"
    assert q("Foo-BF16.gguf") == "BF16"
    assert q("Foo-7B.gguf") is None


def test_gguf_variants_shards_and_mmproj():
    files = [("a-Q4_K_M.gguf", 4 * GB), ("a-Q8_0-00001-of-00002.gguf", 5 * GB),
             ("a-Q8_0-00002-of-00002.gguf", 4 * GB), ("mmproj-F16.gguf", GB // 2),
             ("a-Q2_K.gguf", 2 * GB), ("README.md", 10)]
    vs = hub.build_gguf_variants(files, budget=6 * GB)
    by = {v["quantization"]: v for v in vs}
    assert set(by) == {"Q4_K_M", "Q8_0", "Q2_K"}
    assert by["Q8_0"]["files"][:2] == ["a-Q8_0-00001-of-00002.gguf", "a-Q8_0-00002-of-00002.gguf"]
    assert by["Q8_0"]["size_bytes"] == 9 * GB + GB // 2 and by["Q8_0"]["fits"] is False
    assert "mmproj-F16.gguf" in by["Q2_K"]["files"] and by["Q2_K"]["size_bytes"] == 2 * GB + GB // 2
    assert all(v["format"] == "gguf" and v["editable"] is False for v in vs)
    assert [v["size_bytes"] for v in vs] == sorted(v["size_bytes"] for v in vs)
    hub.mark_recommended(vs)
    assert [v["quantization"] for v in vs if v["recommended"]] == ["Q4_K_M"]


def test_recommended_none_fit_picks_smallest():
    vs = [{"size_bytes": 10, "fits": False, "recommended": False}, {"size_bytes": 5, "fits": False, "recommended": False}]
    hub.mark_recommended(vs)
    assert [v["recommended"] for v in vs] == [False, True]


def test_weight_variants():
    files = [("model-00001-of-00002.safetensors", 3), ("model-00002-of-00002.safetensors", 3),
             ("model.safetensors.index.json", 1), ("pytorch_model.bin", 99), ("config.json", 1)]
    v = hub.build_weight_variant(files, False, "org/x", {"architectures": ["A"]}, 100)
    assert v["format"] == "safetensors" and v["label"] == "full precision" and v["editable"] is True
    assert "pytorch_model.bin" not in v["files"] and v["size_bytes"] == 7
    m = hub.build_weight_variant(files, True, "mlx-community/x-4bit", {"quantization": {"bits": 8}}, 100)
    assert m["format"] == "mlx" and m["quantization"] == "8bit" and m["editable"] is False
    m2 = hub.build_weight_variant(files, True, "mlx-community/x-6bit", None, 100)
    assert m2["quantization"] == "6bit"
    m3 = hub.build_weight_variant(files, True, "mlx-community/x-bf16", None, 100)
    assert m3["label"] == "full precision" and m3["editable"] is True


def test_front_matter_and_summary():
    md = """---
license: mit
tags: [a]
---
<div align="center"><img src="x.png"></div>

# Title

[![badge](https://img)](https://x)

![logo](a.png)

**Foo-7B** is a *fast* language model trained on [lots](http://x) of data. It is great.
"""
    assert not hub.strip_front_matter(md).startswith("---")
    assert hub.strip_front_matter(md).lstrip().startswith("<div")
    assert hub.readme_summary(md) == "Foo-7B is a fast language model trained on lots of data."
    assert hub.readme_summary("# Only heading\n\n![x](y.png)") is None


def test_base_name():
    b = hub.base_model_name
    assert b("bartowski/Qwen2.5-7B-Instruct-GGUF") == "Qwen2.5-7B-Instruct"
    assert b("mlx-community/Qwen2.5-7B-Instruct-4bit") == "Qwen2.5-7B-Instruct"
    assert b("unsloth/gemma-3-4b-it-GGUF") == "gemma-3-4b-it"
    assert b("Qwen/Qwen2.5-7B-Instruct") == "Qwen2.5-7B-Instruct"


def test_formats_and_caps():
    assert hub.detect_formats(["gguf", "safetensors"], "gguf", "a/b") == ["gguf", "safetensors"]
    assert hub.detect_formats(["mlx", "safetensors"], "mlx", "mlx-community/x") == ["mlx"]
    assert hub.detect_formats([], None, "x/Model-GGUF") == ["gguf"]
    c = hub.detect_capabilities(["thinking"], "image-text-to-text", "{{ tools }}")
    assert c == {"vision": True, "tool_use": True, "reasoning": True}
    assert hub.detect_capabilities([], "text-generation", "<think>")["reasoning"] is True
    assert hub.detect_capabilities([], "text-generation", None) == {"vision": False, "tool_use": False, "reasoning": False}


class FakeApi:
    def __init__(self, models=None):
        self.models = models or []
        self.calls = []

    def list_models(self, **kw):
        self.calls.append(kw)
        return list(self.models)


def _mi(rid, downloads=1, tags=(), pipe="text-generation", st=None, lib=None):
    return NS(id=rid, downloads=downloads, likes=2, last_modified=None, tags=list(tags), pipeline_tag=pipe,
              gated=False, library_name=lib, safetensors=st, gguf=None, trending_score=downloads)


def test_search_empty_query_merges_pipelines_and_caches(monkeypatch):
    hub.clear_cache()
    api = FakeApi([_mi("a/m-7B", 5, ["safetensors"], st={"total": 7e9})])
    monkeypatch.setattr(hub, "_api", lambda: api)
    monkeypatch.setattr(hub, "memory_bytes", lambda: 16 * GB)
    r = hub.search("", "trending", [], False, 10)
    assert {c["pipeline_tag"] for c in api.calls} == {"text-generation", "image-text-to-text"}
    assert len(r["results"]) == 1  # deduped
    h = r["results"][0]
    assert h["parameters"] == "7B" and h["formats"] == ["safetensors"]
    assert h["min_size_bytes"] == 14 * GB and h["fits"] is False
    n = len(api.calls)
    hub.search("", "trending", [], False, 10)
    assert len(api.calls) == n  # cached
    assert r["fit_budget_bytes"] == 12 * GB


def test_search_format_filter(monkeypatch):
    hub.clear_cache()
    api = FakeApi([_mi("a/m-GGUF", 5, ["gguf"]), _mi("a/other", 4, ["safetensors"])])
    monkeypatch.setattr(hub, "_api", lambda: api)
    r = hub.search("m", "downloads", ["gguf"], False, 10)
    assert [x["repo_id"] for x in r["results"]] == ["a/m-GGUF"]
    assert api.calls[0]["filter"] == "gguf" and api.calls[0]["sort"] == "downloads" and api.calls[0]["search"] == "m"


def test_routes(monkeypatch):
    from tweakingface_engine.server import create_app
    monkeypatch.setattr(hub, "search", lambda *a, **k: {"results": [], "fit_budget_bytes": 1})
    monkeypatch.setattr(hub, "model_detail", lambda rid: (_ for _ in ()).throw(hub.HubError(404, "nope"))
                        if rid == "x/missing" else {"repo_id": rid})
    monkeypatch.setattr(hub, "avatar", lambda a: {"url": None})
    with TestClient(create_app()) as c:
        assert c.get("/hub/search?q=a&formats=gguf,mlx&limit=3").json() == {"results": [], "fit_budget_bytes": 1}
        assert c.get("/hub/model/org/name").json() == {"repo_id": "org/name"}
        r = c.get("/hub/model/x/missing")
        assert r.status_code == 404 and r.json() == {"detail": "nope"}
        assert c.get("/hub/avatar/Qwen").json() == {"url": None}
        h = c.get("/health").json()
        assert h["memory_bytes"] > 0 and h["fit_budget_bytes"] == int(h["memory_bytes"] * 0.75)


def test_model_detail_mocked(monkeypatch):
    hub.clear_cache()
    sib = [NS(rfilename=n, size=s) for n, s in [("m-Q4_K_M.gguf", 4 * GB), ("m-Q2_K.gguf", GB),
                                                 ("mmproj-f16.gguf", GB // 10), ("README.md", 5)]]
    info = NS(id="o/m-GGUF", downloads=3, likes=1, last_modified=None, tags=["gguf", "license:mit"],
              pipeline_tag="text-generation", gated=False, library_name="gguf", safetensors=None,
              gguf={"total": 7e9, "architecture": "llama", "context_length": 8192, "chat_template": "{{ tools }}"},
              siblings=sib, card_data=None, config=None)

    class Api:
        def model_info(self, rid, **kw):
            return info

    monkeypatch.setattr(hub, "_api", lambda: Api())
    monkeypatch.setattr(hub, "memory_bytes", lambda: 8 * GB)  # budget 6 GB
    monkeypatch.setattr(hub, "_fetch_text", lambda rid, f, *a: "---\nx: 1\n---\n# T\n\nThis model is a tiny test model for unit tests.")
    monkeypatch.setattr(hub, "related_models", lambda rid: [{"repo_id": "o/m", "formats": [], "downloads": 1}])
    d = hub.model_detail("o/m-GGUF")
    assert d["parameters"] == "7B" and d["architecture"] == "llama" and d["context_length"] == 8192
    assert d["license"] == "mit" and d["summary"].startswith("This model is a tiny")
    assert d["readme"].startswith("# T") and d["capabilities"]["tool_use"] and d["capabilities"]["vision"]
    assert [v["quantization"] for v in d["variants"]] == ["Q2_K", "Q4_K_M"]
    assert [v["recommended"] for v in d["variants"]] == [False, True]
    assert d["related"][0]["repo_id"] == "o/m"


# ---- download selection
FILES = [("model.safetensors", 100), ("config.json", 1), ("tokenizer.json", 2), ("tokenizer_config.json", 1),
         ("README.md", 1), ("pytorch_model.bin", 50), ("weights.npz", 5), ("generation_config.json", 1),
         ("chat_template.jinja", 1), ("vocab.txt", 1), ("sub/other.json", 1)]


def test_download_variant_files_add_companions():
    sel = [n for n, _ in dl.select_files(FILES, ["model.safetensors"], ["*.bin"])]
    assert "model.safetensors" in sel and "pytorch_model.bin" not in sel
    for c in ("config.json", "tokenizer.json", "README.md", "generation_config.json", "chat_template.jinja", "vocab.txt"):
        assert c in sel
    assert "sub/other.json" not in sel and "weights.npz" not in sel


def test_download_gguf_variant_only_listed():
    files = [("a-Q4.gguf", 5), ("a-Q8.gguf", 9), ("config.json", 1), ("README.md", 1)]
    assert [n for n, _ in dl.select_files(files, ["a-Q4.gguf"], None)] == ["a-Q4.gguf"]
    with pytest.raises(RuntimeError):
        dl.select_files(files, ["missing.gguf"], None)


def test_download_default_filters():
    sel = [n for n, _ in dl.select_files(FILES, None, None)]
    assert "pytorch_model.bin" not in sel and "model.safetensors" in sel
    assert [n for n, _ in dl.select_files(FILES, None, ["*.json"])] == [
        "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "sub/other.json"]


def test_destination():
    g = [("a.gguf", 1)]
    assert dl.pick_destination(None, g, [], None, "o/r") == "lmstudio"
    assert dl.pick_destination(None, [("m.safetensors", 1)], ["mlx"], None, "o/r") == "lmstudio"
    assert dl.pick_destination(None, [("m.safetensors", 1)], [], None, "o/r") == "hf_cache"
    assert dl.pick_destination("hf_cache", g, [], None, "o/r") == "hf_cache"
