**English** · [Français](README.fr.md) · [Español](README.es.md)

<p align="center">
  <img src="assets/icon/icon_1024.png" alt="TweakingFace" width="180">
</p>

<h1 align="center">TweakingFace</h1>

TweakingFace is a native macOS app for reshaping **local** large language models. Pick a model you already have, change how it behaves, and compare the result against the original in a side-by-side chat, all on your Mac.

The interface is available in English, French and Spanish.

## Screenshots

<p align="center">
  <img src="docs/screenshots/model-search.png" alt="Model Search: browse and download from Hugging Face" width="900"><br>
  <em>Model Search: browse and download from Hugging Face</em>
</p>

<p align="center">
  <img src="docs/screenshots/library.png" alt="Library: every local model, one click to modify it" width="900"><br>
  <em>Library: every local model, one click to modify it</em>
</p>

<p align="center">
  <img src="docs/screenshots/abliteration.png" alt="Abliteration settings" width="900"><br>
  <em>Abliteration settings</em>
</p>

## Features

- **Abliteration**: remove a refusal direction from the weights so the model answers a wider range of requests.
- **Fine-tuning**: train on your own data with SFT, LoRA, QLoRA or DPO (preference optimisation).
- **Merging**: combine two or more compatible models into a single set of weights.
- **Quantization**: convert a model to MLX or GGUF at a smaller precision to save memory and disk space.
- **Layer pruning**: remove blocks of layers that contribute least, to shrink and speed up a model.
- **Distillation**: train a smaller student model to imitate a larger teacher.
- **Persona / system prompt**: write a system prompt or persona and bake it into the chat workflow.
- **Chat compare**: test a model, or run original and modified versions side by side, with streaming output.

## Supported model sources

- **Ollama**: models already pulled into your local Ollama library.
- **LM Studio**: models in your LM Studio folder.
- **Hugging Face**: models in your local Hugging Face cache, or downloaded from the Hub through the app.
- **Local folders**: any model directory you import.

Results are written to `~/TweakingFace/models/<name>/` by default, and can be published to LM Studio.

## Requirements

- Apple Silicon Mac (M1 or later)
- macOS 14 (Sonoma) or later
- [uv](https://docs.astral.sh/uv/) for the Python engine
- Optional: [llama.cpp](https://github.com/ggerganov/llama.cpp) for GGUF conversion and quantization
- Optional: [Ollama](https://ollama.com) as a model source

## Build

Build a self-contained application bundle:

```sh
scripts/build_app.sh
```

The app is produced at `build/TweakingFace.app`.

## Run in development

The app starts the Python engine itself, but you can also run each part by hand.

Start the engine (listens on `127.0.0.1:8765` by default):

```sh
cd engine && uv run tweakingface-engine
```

In another terminal, start the app:

```sh
cd app && swift run
```

## Project layout

```
TweakingFace/
├── app/                  SwiftUI interface (Swift Package, macOS 14+)
├── engine/               Python engine (uv, FastAPI on 127.0.0.1)
├── assets/icon/          App icon sources (PNG and AppIcon.icns)
├── scripts/build_app.sh  Assembles TweakingFace.app
├── docs/SPEC.md          Technical specification
├── README.md             English
├── README.fr.md          Français
└── README.es.md          Español
```

## Responsible use

Only modify models whose licence allows it. Many models restrict fine-tuning, redistribution or removing safety behaviour, and some licences forbid it outright. You are responsible for the models you change, for how you use them, and for the outputs they produce.
