"""Entry point: `tweakingface-engine --host 127.0.0.1 --port 8765`."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time


def _ppid_of(pid: int) -> int:
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip() or 0)
    except Exception:
        return -1


def _comm_of(pid: int) -> str:
    try:
        return subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True,
                              timeout=2).stdout.strip()
    except Exception:
        return ""


def _watch_parent() -> None:
    """Exit when the parent process (the app, or `uv` launched by the app) dies."""
    parent = os.getppid()
    via_uv = os.path.basename(_comm_of(parent)).startswith("uv")
    while True:
        time.sleep(2)
        dead = os.getppid() != parent or os.getppid() == 1
        if not dead and via_uv and _ppid_of(parent) == 1:
            dead = True  # app died; uv became an orphan but is still our parent
        if dead:
            try:
                from .jobs import manager
                for ctx in list(manager.ctxs.values()):
                    ctx.kill_processes()
            except Exception:
                pass
            os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser(prog="tweakingface-engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-parent-watch", action="store_true", help="do not exit when the parent dies")
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if not args.no_parent_watch:
        threading.Thread(target=_watch_parent, name="parent-watch", daemon=True).start()
    import uvicorn
    uvicorn.run("tweakingface_engine.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
