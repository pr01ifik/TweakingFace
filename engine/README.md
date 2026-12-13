# TweakingFace engine

Python 3.12 engine of TweakingFace: a local FastAPI server (default `127.0.0.1:8765`) that discovers
local LLMs (Ollama, LM Studio, Hugging Face cache, imported folders, TweakingFace outputs) and runs
jobs on them: download, abliteration, LoRA/DPO fine-tuning, merging, quantization, layer pruning,
distillation, persona/system prompt, export (Ollama / LM Studio / GGUF), plus a streaming test chat.
The API contract is `docs/SPEC.md` section 2.

## Run

```bash
cd engine
uv sync                                  # fetches Python 3.12 + dependencies
uv run tweakingface-engine --port 8765   # --host 127.0.0.1 by default
curl localhost:8765/health
curl "localhost:8765/models?refresh=true"
```

The engine exits by itself when its parent process dies (the SwiftUI app launches it with
`uv run --project <engineDir> tweakingface-engine --port 8765`). Use `--no-parent-watch` to disable.

## Tests

```bash
uv run pytest -q
```

Tests use fake Ollama / LM Studio / HF trees in `tmp_path` and never touch your real `~/TweakingFace`.

## Files

* Settings: `~/TweakingFace/settings.json` (the HF token is stored there with mode 600 and is only
  ever returned as `"***"`). Outputs: `~/TweakingFace/models/<output_name>/`.
* Persona files: `~/TweakingFace/personas/<name>/`. Imported folders: `~/TweakingFace/imports.json`.

## Layout

```
tweakingface_engine/
  __main__.py   CLI + parent watchdog        server.py   FastAPI routes
  settings.py   persisted settings           discovery.py model discovery (stable id = sha1(path)[:12])
  jobs.py       FIFO queue, 1 worker thread, cooperative cancel, stdout/log capture
  chat.py       SSE chat, 1 cached model     specs.py    job parameter defaults / validation
  ops/          download abliterate finetune merge quantize prune distill persona export
  utils/        modelio.py gguf_meta.py llamacpp.py datasets_io.py
```

## Notes and limits

* Heavy libraries (torch, transformers, mlx) are imported lazily inside jobs, so `/health` and `/models` are fast.
* GGUF files (Ollama, LM Studio) are not editable at weight level; only Persona and Export apply.
  `GET /models/{id}/source` suggests the original Hugging Face repo.
* GGUF conversion/quantization needs llama.cpp: set `llama_cpp_dir` in settings (folder containing
  `convert_hf_to_gguf.py` and `build/bin/llama-quantize`) or put `llama-quantize` on `PATH`.
  Without it the job fails with explicit instructions.
* Fine-tuning: backend `auto` = MLX (`mlx_lm lora` + `fuse` as subprocesses) on Apple Silicon, torch
  (peft + trl) otherwise or for DPO. QLoRA on MLX quantizes the base to 4 bit first; on torch it falls
  back to LoRA unless CUDA/bitsandbytes is available.
* Abliteration `layer_fraction` is only used as a fallback when the automatic layer search has no candidates.
* No text watermarking and no watermark removal are implemented, by design.
