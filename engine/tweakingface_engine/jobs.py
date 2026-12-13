"""Job queue: FIFO, single worker thread, cooperative cancellation, progress/log capture."""
from __future__ import annotations

import importlib
import io
import logging
import re
import subprocess
import sys
import threading
import traceback
import uuid
from datetime import datetime, timezone
from queue import Queue
from typing import Any, Callable, Dict, List, Optional

from .utils.modelio import JobCancelled

KINDS = ["download", "abliterate", "finetune", "merge", "quantize", "prune", "distill", "persona", "export"]
MAX_LOG_LINES = 3000
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobContext:
    """Handed to every op: progress reporting, logging, cancellation."""

    def __init__(self, job: dict, manager: "JobManager"):
        self._job = job
        self._m = manager
        self.cancel_event = threading.Event()
        self._procs: List[subprocess.Popen] = []

    # progress / logs
    def progress(self, value: Optional[float] = None, stage: Optional[str] = None) -> None:
        with self._m.lock:
            if value is not None:
                self._job["progress"] = max(0.0, min(1.0, float(value)))
            if stage is not None:
                self._job["stage"] = stage

    def log(self, msg: str) -> None:
        msg = _ANSI.sub("", str(msg))
        for line in msg.splitlines() or [""]:
            self._m._append_log(self._job, line)

    # cancellation
    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()

    def register_process(self, p: subprocess.Popen) -> None:
        self._procs.append(p)
        if self.cancelled:
            p.terminate()

    def kill_processes(self) -> None:
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass

    def run_subprocess(self, cmd: List[str], on_line: Optional[Callable[[str], None]] = None,
                       env: Optional[dict] = None, cwd: Optional[str] = None) -> int:
        """Run a command, streaming its output to the job log. Returns exit code."""
        import os
        self.log("$ " + " ".join(cmd))
        e = dict(os.environ)
        e.update(env or {})
        e["PYTHONUNBUFFERED"] = "1"
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, env=e, cwd=cwd)
        self.register_process(p)
        assert p.stdout is not None
        buf = ""
        while True:
            ch = p.stdout.read(1)
            if ch == "":
                break
            if ch in "\r\n":
                if buf.strip():
                    self.log(buf)
                    if on_line:
                        try:
                            on_line(buf)
                        except Exception:
                            pass
                buf = ""
            else:
                buf += ch
        if buf.strip():
            self.log(buf)
            if on_line:
                on_line(buf)
        rc = p.wait()
        self.check_cancel()
        return rc


class _ThreadRouter(io.TextIOBase):
    """Routes writes from the worker thread to the current job log; other threads pass through."""

    def __init__(self, orig, manager: "JobManager"):
        self.orig = orig
        self.m = manager
        self.buf = ""

    def write(self, s: str) -> int:
        if threading.current_thread() is self.m.worker_thread and self.m.current_ctx is not None:
            self.buf += s
            while True:
                idx = min([i for i in (self.buf.find("\n"), self.buf.find("\r")) if i >= 0], default=-1)
                if idx < 0:
                    break
                line, self.buf = self.buf[:idx], self.buf[idx + 1:]
                if line.strip():
                    self.m.current_ctx.log(line)
            return len(s)
        try:
            return self.orig.write(s)
        except Exception:
            return len(s)

    def flush(self) -> None:
        try:
            self.orig.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return False


class _LogHandler(logging.Handler):
    def __init__(self, manager: "JobManager"):
        super().__init__(level=logging.INFO)
        self.m = manager

    def emit(self, record: logging.LogRecord) -> None:
        if threading.current_thread() is self.m.worker_thread and self.m.current_ctx is not None:
            try:
                self.m.current_ctx.log(f"[{record.name}] {record.getMessage()}")
            except Exception:
                pass


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: Dict[str, dict] = {}
        self.order: List[str] = []
        self.ctxs: Dict[str, JobContext] = {}
        self.queue: "Queue[str]" = Queue()
        self.worker_thread: Optional[threading.Thread] = None
        self.current_ctx: Optional[JobContext] = None
        self._started = False

    # lifecycle
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.worker_thread = threading.Thread(target=self._worker, name="tf-worker", daemon=True)
        self.worker_thread.start()
        sys.stdout = _ThreadRouter(sys.stdout, self)  # type: ignore[assignment]
        sys.stderr = _ThreadRouter(sys.stderr, self)  # type: ignore[assignment]
        logging.getLogger().addHandler(_LogHandler(self))
        logging.getLogger().setLevel(logging.INFO)

    def _append_log(self, job: dict, line: str) -> None:
        with self.lock:
            logs = job["logs"]
            is_bar = "%|" in line or "it/s]" in line or "s/it]" in line
            if logs and is_bar and ("%|" in logs[-1] or "it/s]" in logs[-1] or "s/it]" in logs[-1]):
                logs[-1] = line
            else:
                logs.append(line)
            if len(logs) > MAX_LOG_LINES:
                del logs[: len(logs) - MAX_LOG_LINES]

    # API
    def submit(self, kind: str, params: dict) -> dict:
        job = {
            "id": uuid.uuid4().hex[:12], "kind": kind, "status": "queued", "progress": 0.0,
            "stage": "queued", "logs": [], "result": None, "error": None,
            "created_at": _now(), "params": params,
        }
        with self.lock:
            self.jobs[job["id"]] = job
            self.order.append(job["id"])
            self.ctxs[job["id"]] = JobContext(job, self)
        self.queue.put(job["id"])
        return job

    def get(self, job_id: str) -> Optional[dict]:
        with self.lock:
            j = self.jobs.get(job_id)
            return _snapshot(j) if j else None

    def list(self) -> List[dict]:
        with self.lock:
            return [_snapshot(self.jobs[i]) for i in self.order]

    def cancel(self, job_id: str) -> Optional[dict]:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None:
                return None
            ctx = self.ctxs[job_id]
            if j["status"] == "queued":
                j["status"] = "cancelled"
                j["stage"] = "cancelled"
                ctx.cancel_event.set()
            elif j["status"] == "running":
                ctx.cancel_event.set()
                j["stage"] = "cancelling…"
                ctx.kill_processes()
            return _snapshot(j)

    # worker
    def _worker(self) -> None:
        while True:
            job_id = self.queue.get()
            with self.lock:
                job = self.jobs[job_id]
                ctx = self.ctxs[job_id]
                if job["status"] != "queued":
                    continue
                job["status"] = "running"
                job["stage"] = "starting"
            self.current_ctx = ctx
            try:
                from . import settings as _st
                tok = _st.hf_token()
                if tok:
                    import os
                    os.environ["HF_TOKEN"] = tok
                mod = importlib.import_module(f"tweakingface_engine.ops.{job['kind']}")
                result = mod.run(ctx, job["params"])
                ctx.check_cancel()
                with self.lock:
                    job["result"] = result
                    job["status"] = "done"
                    job["progress"] = 1.0
                    job["stage"] = "done"
                from . import discovery
                discovery.invalidate()
            except JobCancelled:
                with self.lock:
                    job["status"] = "cancelled"
                    job["stage"] = "cancelled"
            except BaseException as e:  # noqa: BLE001
                ctx.log(traceback.format_exc())
                with self.lock:
                    if ctx.cancelled:
                        job["status"] = "cancelled"
                        job["stage"] = "cancelled"
                    else:
                        job["status"] = "failed"
                        job["stage"] = "failed"
                        job["error"] = f"{type(e).__name__}: {e}" if not isinstance(e, (ValueError, RuntimeError)) else str(e)
            finally:
                self.current_ctx = None
                _free_memory()


def _free_memory() -> None:
    import gc
    gc.collect()
    try:
        if "torch" in sys.modules:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception:
        pass


def _snapshot(j: dict) -> dict:
    s = dict(j)
    s["logs"] = list(j["logs"])
    return s


def get_op(kind: str):
    return importlib.import_module(f"tweakingface_engine.ops.{kind}")


manager = JobManager()
