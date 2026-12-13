import os

import pytest


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("TWEAKINGFACE_HOME_OVERRIDE", str(home))
    monkeypatch.setenv("HF_HOME", str(home / ".cache" / "huggingface"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    from tweakingface_engine import discovery
    discovery.invalidate()
    yield home
    discovery.invalidate()
