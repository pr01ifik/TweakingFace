"""Chat streaming with a single cached model (LRU 1)."""
from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Dict, Generator, List, Optional

from . import discovery
from .utils import llamacpp

_lock = threading.RLock()          # protects the cache
_gen_lock = threading.Lock()       # one generation at a time
_load_lock = threading.Lock()
_cache: Dict[str, Any] = {"id": None, "kind": None, "model": None, "tok": None}


class ChatError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def unload() -> None:
    with _lock:
        _cache.update({"id": None, "kind": None, "model": None, "tok": None})
    import gc
    gc.collect()
    try:
        if "mlx.core" in sys.modules:
            import mlx.core as mx
            mx.clear_cache()
        if "torch" in sys.modules:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass


def _is_arm_mac() -> bool:
    import platform
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _mlx_ok() -> bool:
    import importlib.util
    return _is_arm_mac() and importlib.util.find_spec("mlx_lm") is not None


def _build_messages(messages: List[Dict[str, str]], system: Optional[str]) -> List[Dict[str, str]]:
    msgs = [dict(m) for m in messages]
    if system:
        msgs = [m for m in msgs if m.get("role") != "system"]
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def _load(m: dict):
    """Load model into the cache. Returns kind."""
    with _lock:
        if _cache["id"] == m["id"]:
            return _cache["kind"]
    unload()
    kind = None
    if _mlx_ok() and m["format"] in ("mlx", "safetensors"):
        try:
            from mlx_lm import load
            model, tok = load(m["path"])
            kind = "mlx"
            obj = (model, tok)
        except Exception as e:
            if m["format"] == "mlx":
                raise ChatError(f"Cannot load MLX model: {e}", 500)
            kind = None
    if kind is None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from .utils.modelio import device
            dev = device()
            tok = AutoTokenizer.from_pretrained(m["path"])
            model = AutoModelForCausalLM.from_pretrained(
                m["path"], dtype=torch.bfloat16 if dev != "cpu" else torch.float32, low_cpu_mem_usage=True).to(dev).eval()
        except Exception as e:
            raise ChatError(f"Cannot load model: {e}", 500)
        kind, obj = "torch", (model, tok)
    with _lock:
        _cache.update({"id": m["id"], "kind": kind, "model": obj[0], "tok": obj[1]})
    return kind


def _sse(d: dict) -> str:
    return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"


def start(model_id: str, messages: List[Dict[str, str]], system: Optional[str], max_tokens: int,
          temperature: float) -> Generator[str, None, None]:
    """Validate + load synchronously (raises ChatError), then return the SSE generator."""
    m = discovery.get_model(model_id)
    if m is None:
        raise ChatError(f"Unknown model id: {model_id}", 404)
    msgs = _build_messages(messages, system)
    if m["format"] == "gguf":
        if m["source"] != "ollama":
            raise ChatError(
                "GGUF models can only be chatted with through Ollama, and this GGUF is not installed in Ollama. "
                "Use the Export job (target 'ollama') first, or chat with the original safetensors/MLX weights.")
        if not llamacpp.ollama_running():
            raise ChatError("Ollama is not running. Start the Ollama app (or `ollama serve`) and try again.")
        return _ollama_stream(m["name"], msgs, max_tokens, temperature)
    with _load_lock:
        kind = _load(m)
        model, tok = _cache["model"], _cache["tok"]
    return _local_stream(kind, model, tok, msgs, max_tokens, temperature)


def _ollama_stream(name: str, msgs, max_tokens: int, temperature: float):
    import httpx

    def gen():
        t0 = time.time()
        n = 0
        tps = 0.0
        try:
            with httpx.stream("POST", "http://localhost:11434/api/chat", timeout=httpx.Timeout(600, connect=5),
                              json={"model": name, "messages": msgs, "stream": True,
                                    "options": {"num_predict": max_tokens, "temperature": temperature}}) as r:
                if r.status_code != 200:
                    r.read()
                    yield _sse({"delta": f"[Ollama error {r.status_code}: {r.text[:200]}]"})
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    c = (d.get("message") or {}).get("content", "")
                    if c:
                        n += 1
                        yield _sse({"delta": c})
                    if d.get("done"):
                        if d.get("eval_count") and d.get("eval_duration"):
                            tps = d["eval_count"] / (d["eval_duration"] / 1e9)
                        break
        except Exception as e:
            yield _sse({"delta": f"[Ollama error: {e}]"})
        if not tps:
            tps = n / max(1e-6, time.time() - t0)
        yield _sse({"done": True, "tokens_per_s": round(tps, 2)})
    return gen()


def _local_stream(kind: str, model, tok, msgs, max_tokens: int, temperature: float):

    def prompt_text():
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"

    def gen_mlx():
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        prompt = prompt_text()
        tk = getattr(tok, "_tokenizer", tok)
        ids = tk.encode(prompt, add_special_tokens=False) if hasattr(tk, "encode") else prompt
        tps = 0.0
        for resp in stream_generate(model, tok, prompt=ids, max_tokens=max_tokens,
                                    sampler=make_sampler(temp=float(temperature))):
            tps = resp.generation_tps or tps
            if resp.text:
                yield _sse({"delta": resp.text})
        yield _sse({"done": True, "tokens_per_s": round(float(tps), 2)})

    def gen_torch():
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        dev = next(model.parameters()).device
        enc = tok(prompt_text(), return_tensors="pt", add_special_tokens=False).to(dev)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        stop = threading.Event()

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return stop.is_set()

        kwargs = dict(**enc, max_new_tokens=max_tokens, streamer=streamer,
                      stopping_criteria=StoppingCriteriaList([Stop()]),
                      do_sample=temperature > 0, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if temperature > 0:
            kwargs["temperature"] = float(temperature)
        t = threading.Thread(target=lambda: model.generate(**kwargs), daemon=True)
        t0, n = time.time(), 0
        t.start()
        try:
            for piece in streamer:
                n += 1
                yield _sse({"delta": piece})
        finally:
            stop.set()
        t.join(timeout=30)
        yield _sse({"done": True, "tokens_per_s": round(n / max(1e-6, time.time() - t0), 2)})

    def wrapper():
        _gen_lock.acquire()
        try:
            yield from (gen_mlx() if kind == "mlx" else gen_torch())
        except GeneratorExit:
            raise
        except Exception as e:
            yield _sse({"delta": f"\n[Generation error: {e}]"})
            yield _sse({"done": True, "tokens_per_s": 0.0})
        finally:
            _gen_lock.release()
    return wrapper()
