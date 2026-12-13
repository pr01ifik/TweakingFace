"""Persistent settings stored in ~/TweakingFace/settings.json."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

_lock = threading.Lock()


def home() -> Path:
    return Path(os.environ.get("TWEAKINGFACE_HOME_OVERRIDE") or os.path.expanduser("~"))


def app_dir() -> Path:
    return home() / "TweakingFace"


def settings_path() -> Path:
    return app_dir() / "settings.json"


class Settings(BaseModel):
    output_dir: str = ""
    hf_token: Optional[str] = None
    llama_cpp_dir: Optional[str] = None
    lmstudio_dir: str = ""
    ollama_dir: str = ""

    def with_defaults(self) -> "Settings":
        h = home()
        s = self.model_copy()
        if not s.output_dir:
            s.output_dir = str(h / "TweakingFace" / "models")
        if not s.lmstudio_dir:
            s.lmstudio_dir = str(h / ".lmstudio" / "models")
        if not s.ollama_dir:
            s.ollama_dir = str(h / ".ollama" / "models")
        return s


class SettingsUpdate(BaseModel):
    output_dir: Optional[str] = None
    hf_token: Optional[str] = None
    llama_cpp_dir: Optional[str] = None
    lmstudio_dir: Optional[str] = None
    ollama_dir: Optional[str] = None


def load() -> Settings:
    p = settings_path()
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    known = {k: v for k, v in data.items() if k in Settings.model_fields}
    return Settings(**known).with_defaults()


def save(s: Settings) -> None:
    with _lock:
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(s.model_dump(), indent=2))
        os.chmod(tmp, 0o600)
        tmp.replace(p)


def public_view(s: Settings) -> dict:
    d = s.model_dump()
    d["hf_token"] = "***" if s.hf_token else None
    return d


def update(upd: dict) -> Settings:
    """Apply a PUT body. hf_token '***' means unchanged; '' or null clears it."""
    cur = load()
    for k, v in upd.items():
        if k not in Settings.model_fields:
            continue
        if k == "hf_token":
            if v == "***":
                continue
            cur.hf_token = v or None
        elif k in ("llama_cpp_dir",):
            setattr(cur, k, v or None)
        else:
            if v:
                setattr(cur, k, v)
    save(cur)
    return load()


def output_dir() -> Path:
    p = Path(load().output_dir).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def hf_token() -> Optional[str]:
    return load().hf_token or os.environ.get("HF_TOKEN") or None
