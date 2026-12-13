"""FastAPI app implementing the HTTP API described in docs/SPEC.md section 2."""
from __future__ import annotations

import importlib.util
from contextlib import asynccontextmanager
import platform
import sys
import threading
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, chat, discovery, hub, settings, specs
from .jobs import KINDS, manager
from .utils import llamacpp

_device_cache: Dict[str, Any] = {"device": None}


def _detect_device_bg() -> None:
    try:
        from .utils.modelio import device
        _device_cache["device"] = device()
    except Exception:
        _device_cache["device"] = "cpu"


def _device_guess() -> str:
    if _device_cache["device"]:
        return _device_cache["device"]
    return "mps" if (sys.platform == "darwin" and platform.machine() == "arm64") else "cpu"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_id: str
    messages: List[ChatMessage]
    system: Optional[str] = None
    max_tokens: int = 512
    temperature: float = 0.7


class ImportRequest(BaseModel):
    path: str


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        manager.start()
        threading.Thread(target=_detect_device_bg, daemon=True).start()
        yield

    app = FastAPI(title="TweakingFace engine", version=__version__, lifespan=lifespan)

    # ---- error shapes: always {"detail": "message"}
    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        msgs = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", []) if x != "body")
            msgs.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
        return JSONResponse(status_code=422, content={"detail": "; ".join(msgs) or "Invalid request"})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

    # ---- system
    @app.get("/health")
    def health() -> dict:
        s = settings.load()
        return {
            "status": "ok", "version": __version__, "device": _device_guess(),
            "backends": {
                "torch": importlib.util.find_spec("torch") is not None,
                "mlx": importlib.util.find_spec("mlx_lm") is not None and sys.platform == "darwin"
                       and platform.machine() == "arm64",
                "llama_cpp": llamacpp.available(),
                "ollama": llamacpp.ollama_cli() is not None or llamacpp.ollama_running(),
            },
            "output_dir": s.output_dir,
            "memory_bytes": hub.memory_bytes(),
            "fit_budget_bytes": hub.fit_budget_bytes(),
        }

    @app.get("/settings")
    def get_settings() -> dict:
        return settings.public_view(settings.load())

    @app.put("/settings")
    def put_settings(body: Dict[str, Any] = Body(...)) -> dict:
        s = settings.update(body)
        discovery.invalidate()
        return settings.public_view(s)

    # ---- Hugging Face search (sync routes: run in FastAPI's threadpool)
    @app.get("/hub/search")
    def hub_search(q: str = "", sort: str = "trending", formats: str = "", fits_only: bool = False,
                   limit: int = 40) -> dict:
        fm = [f.strip().lower() for f in formats.split(",") if f.strip()]
        try:
            return hub.search(q, sort, fm, fits_only, limit)
        except hub.HubError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/hub/model/{repo_id:path}")
    def hub_model(repo_id: str) -> dict:
        try:
            return hub.model_detail(repo_id)
        except hub.HubError as e:
            raise HTTPException(e.status, e.message)

    @app.get("/hub/avatar/{author}")
    def hub_avatar(author: str) -> dict:
        return hub.avatar(author)

    # ---- models
    @app.get("/models")
    def models(refresh: bool = False) -> list:
        return discovery.list_models(refresh)

    @app.post("/models/import")
    def models_import(req: ImportRequest) -> dict:
        try:
            return discovery.import_path(req.path)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/models/{model_id}")
    def model_get(model_id: str) -> dict:
        m = discovery.get_model(model_id)
        if m is None:
            raise HTTPException(404, f"Unknown model id: {model_id}")
        return m

    @app.get("/models/{model_id}/source")
    def model_source(model_id: str) -> dict:
        try:
            return {"candidates": discovery.source_candidates(model_id)}
        except KeyError:
            raise HTTPException(404, f"Unknown model id: {model_id}")

    @app.delete("/models/{model_id}")
    def model_delete(model_id: str) -> dict:
        try:
            discovery.delete_model(model_id)
        except KeyError:
            raise HTTPException(404, f"Unknown model id: {model_id}")
        except PermissionError as e:
            raise HTTPException(403, str(e))
        return {"deleted": True, "id": model_id}

    # ---- jobs
    @app.post("/jobs/{kind}")
    def create_job(kind: str, body: Dict[str, Any] = Body(default_factory=dict)) -> dict:
        if kind not in KINDS:
            raise HTTPException(404, f"Unknown job kind '{kind}'. Valid kinds: {', '.join(KINDS)}")
        try:
            params = specs.build_params(kind, body)
        except ValueError as e:
            raise HTTPException(422, str(e))
        for mid in specs.model_refs(kind, params):
            if discovery.get_model(mid) is None:
                raise HTTPException(404, f"Unknown model id: {mid}")
        chat.unload()  # free memory for the heavy job
        job = manager.submit(kind, params)
        return {"job_id": job["id"]}

    @app.get("/jobs")
    def list_jobs() -> list:
        return manager.list()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        j = manager.get(job_id)
        if j is None:
            raise HTTPException(404, f"Unknown job: {job_id}")
        return j

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        j = manager.cancel(job_id)
        if j is None:
            raise HTTPException(404, f"Unknown job: {job_id}")
        return j

    # ---- chat
    @app.post("/chat")
    def chat_endpoint(req: ChatRequest):
        try:
            gen = chat.start(req.model_id, [m.model_dump() for m in req.messages], req.system,
                             req.max_tokens, req.temperature)
        except chat.ChatError as e:
            raise HTTPException(e.status, str(e))
        return StreamingResponse(gen, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
