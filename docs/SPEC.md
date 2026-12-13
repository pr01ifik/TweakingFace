# TweakingFace — Spécification technique (source de vérité)

App macOS (Apple Silicon) pour modifier des LLM **locaux** : modèles Ollama, LM Studio,
cache Hugging Face, ou dossiers locaux. UI trilingue **FR / EN / ES**.

## 1. Architecture

```
TweakingFace/
├── app/                  # SwiftUI (Swift Package, macOS 14+), interface seulement
│   ├── Package.swift
│   ├── Sources/TweakingFace/...
│   └── Resources/{en,fr,es}.lproj/Localizable.strings
├── engine/               # Moteur Python 3.12 (uv), FastAPI sur 127.0.0.1
│   ├── pyproject.toml
│   └── tweakingface_engine/...
├── assets/icon/          # Icône (PNG 1024 + AppIcon.icns)
├── scripts/build_app.sh  # Assemble TweakingFace.app
└── docs/SPEC.md
```

* **Pourquoi ce choix** : tout l'écosystème ML (torch, transformers, peft, trl, mlx-lm)
  est en Python → le moteur est en Python. L'UI native Mac est en SwiftUI. Rust n'apporte rien ici.
* L'app Swift lance le moteur en sous-processus :
  `uv run --project <engineDir> tweakingface-engine --port 8765`
  puis interroge `GET /health` jusqu'à ce qu'il réponde. `engineDir` = `Contents/Resources/engine`
  dans l'app packagée, sinon `../engine` relatif au dépôt (dev), surchargeable dans Réglages.
  Chemin de `uv` : chercher `~/.local/bin/uv`, `/opt/homebrew/bin/uv`, `/usr/local/bin/uv`, puis PATH.
* Le moteur s'arrête quand l'app quitte (l'app tue le process ; le moteur s'arrête aussi si son
  parent meurt — vérifier `os.getppid()` périodiquement).
* Sorties par défaut : `~/TweakingFace/models/<output_name>/` (format HF safetensors ou MLX).
  Option « publier dans LM Studio » : copie/lien vers `~/.lmstudio/models/tweakingface/<output_name>/`.

## 2. API HTTP du moteur (JSON, port 8765 par défaut)

Toutes les erreurs : HTTP 4xx/5xx avec `{"detail": "message lisible"}`.

### Système
* `GET /health` → `{"status":"ok","version":"1.0.0","device":"mps|cuda|cpu",
  "backends":{"torch":bool,"mlx":bool,"llama_cpp":bool,"ollama":bool},
  "output_dir":"/Users/.../TweakingFace/models"}`
* `GET /settings` / `PUT /settings` → `{"output_dir":str,"hf_token":str|null,
  "llama_cpp_dir":str|null,"lmstudio_dir":str,"ollama_dir":str}` (persisté dans
  `~/TweakingFace/settings.json`; `hf_token` jamais renvoyé en clair : `"***"` s'il existe).

### Modèles
* `GET /models?refresh=bool` → liste de `Model` :
  ```json
  {"id":"stable-hash","name":"Qwen2.5-7B-Instruct","source":"ollama|lmstudio|huggingface|local|tweakingface",
   "format":"safetensors|mlx|gguf","path":"/abs/path","size_bytes":123,
   "architecture":"Qwen2ForCausalLM|null","parameters":"7B|null","quantization":"Q4_K_M|4bit|null",
   "editable":true,"notes":"…|null"}
  ```
  `editable` = poids modifiables (safetensors HF ou MLX non quantifié). Un GGUF n'est pas
  éditable pour les opérations sur poids (seulement Persona / export Ollama) ; `notes`
  explique pourquoi et `GET /models/{id}/source` propose le dépôt HF d'origine.
* Découverte :
  * **Ollama** : `~/.ollama/models/manifests/registry.ollama.ai/<ns>/<name>/<tag>` → layer
    `application/vnd.ollama.image.model` → `~/.ollama/models/blobs/sha256-<hex>` (GGUF).
    Plus `GET http://localhost:11434/api/tags` si le serveur tourne.
  * **LM Studio** : `~/.lmstudio/models/<publisher>/<repo>/` et `~/.cache/lm-studio/models/` (GGUF ou MLX).
  * **Hugging Face** : `$HF_HOME/hub` ou `~/.cache/huggingface/hub/models--org--name/snapshots/<rev>/`.
  * **TweakingFace** : dossier de sortie. **Local** : dossiers ajoutés via `POST /models/import`.
* `POST /models/import` `{"path":str}` → `Model`
* `GET /models/{id}/source` → `{"candidates":["org/repo", …]}` (depuis métadonnées GGUF
  `general.base_model.*`/`general.name` ou nom du dossier).
* `DELETE /models/{id}` → supprime uniquement les modèles `source=="tweakingface"`.

### Recherche Hugging Face (façon LM Studio « Model Search »)
Données lues en direct sur huggingface.co via `huggingface_hub` (token des réglages si présent).
Résultats mis en cache mémoire 10 min. `fits` = taille ≤ `fit_budget_bytes` (75 % de la RAM,
exposé aussi dans `/health` sous `memory_bytes` et `fit_budget_bytes`).

* `GET /hub/search?q=&sort=trending|downloads|likes|updated&formats=gguf,mlx,safetensors&fits_only=false&limit=40`
  * `q` vide = modèles tendance `text-generation` / `image-text-to-text`.
  * `formats` filtre par format détecté (tags `gguf`, `mlx`, `safetensors` / bibliothèque).
  → `{"results":[HubModel], "fit_budget_bytes":int}`
  ```json
  HubModel = {"repo_id":"org/name","author":"org","name":"name","downloads":111248,"likes":35,
   "last_modified":"iso","pipeline_tag":"text-generation","formats":["gguf","mlx"],
   "parameters":"26.4B|null","gated":false,
   "capabilities":{"vision":bool,"tool_use":bool,"reasoning":bool},
   "summary":"1re phrase du README ou null (seulement dans /hub/model)",
   "min_size_bytes":int|null,"fits":bool|null}
  ```
* `GET /hub/model/{repo_id:path}` → `HubModel` complet +
  `{"architecture":str|null,"context_length":int|null,"license":str|null,"readme":"markdown sans front-matter",
    "variants":[Variant],"related":[{"repo_id","formats","downloads"}]}`
  * `Variant = {"id":"stable","label":"Q4_K_M | 4bit | full precision","format":"gguf|mlx|safetensors",
     "quantization":str|null,"files":["…"],"size_bytes":int,"fits":bool,"editable":bool,"recommended":bool}`
  * GGUF : un variant par quantification (fichiers découpés `-0000x-of-0000y` regroupés,
    `mmproj*` ajouté aux variants si présent). MLX : un variant (bits lus dans config.json
    ou le nom). Safetensors : un variant « full precision », `editable=true`.
  * `recommended` = le plus gros variant qui tient (`fits`), sinon le plus petit.
  * `related` = jusqu'à 8 dépôts dérivés (GGUF/MLX/originaux) trouvés par recherche du nom de base.
  * Capacités : vision (pipeline `image-text-to-text` ou tags vision/multimodal), tool_use (tags
    tool/function-calling ou chat template contenant `tools`), reasoning (tags reasoning/thinking
    ou template contenant `<think>`/`reasoning`).
* `GET /hub/avatar/{author}` → `{"url":str|null}` (API orgs puis users de HF, mis en cache).
* Téléchargement : job `download` existant, avec en plus `variant_files=[…]` (prioritaire sur
  `allow_patterns` ; les petits fichiers de config/tokenizer/README sont ajoutés automatiquement pour
  mlx/safetensors) et `destination="hf_cache"|"lmstudio"` (défaut `lmstudio` pour gguf/mlx =
  `~/.lmstudio/models/<org>/<repo>/`, sinon cache HF). Progression **à l'octet près**
  (pas seulement par fichier), `result` contient `output_path` et `model_id` (id de `/models`).

### Tâches longues (jobs)
* `POST /jobs/{kind}` body = paramètres ci-dessous → `{"job_id":str}`
* `GET /jobs` → `[Job]`, `GET /jobs/{id}` → `Job`, `POST /jobs/{id}/cancel`
* `Job` = `{"id","kind","status":"queued|running|done|failed|cancelled","progress":0..1,
  "stage":"texte court","logs":["…"],"result":{"output_path":str,…}|null,"error":str|null,
  "created_at":iso,"params":{…}}`
* Un seul job lourd à la fois (file FIFO). Annulation coopérative.

| kind | paramètres (défauts) |
|---|---|
| `download` | `repo_id`, `revision=null`, `allow_patterns=null` |
| `abliterate` | `model_id`, `output_name`, `harmful_dataset="mlabonne/harmful_behaviors"`, `harmless_dataset="mlabonne/harmless_alpaca"`, `n_samples=128`, `layer=null` (null = recherche auto du meilleur calque), `layer_fraction=0.6`, `scale=1.0`, `method="projection"\|"norm_preserving"`, `targets=["embed","o_proj","down_proj"]`, `dtype="bfloat16"` |
| `finetune` | `model_id`, `output_name`, `dataset` (chemin .jsonl ou id HF), `dataset_format="auto"\|"chat"\|"alpaca"\|"text"\|"preference"`, `method="lora"\|"qlora"\|"dora"\|"full"\|"dpo"`, `backend="auto"\|"mlx"\|"torch"`, `rank=16`, `alpha=32`, `dropout=0.05`, `learning_rate=1e-4`, `epochs=1`, `max_steps=null`, `batch_size=1`, `grad_accum=4`, `max_seq_len=2048`, `target_modules="all-linear"`, `fuse=true` |
| `merge` | `models=[{"model_id","weight"}]`, `base_model_id=null`, `method="linear"\|"slerp"\|"task_arithmetic"\|"ties"\|"dare_ties"`, `t=0.5`, `density=0.5`, `output_name` |
| `quantize` | `model_id`, `target="mlx"\|"gguf"`, `bits=4` (mlx: 2/3/4/6/8), `gguf_type="Q4_K_M"`, `group_size=64`, `output_name` |
| `prune` | `model_id`, `output_name`, `method="layer_drop"`, `n_layers=4`, `layers=null` (null = auto par distance angulaire entre états cachés), `calibration_samples=64` |
| `distill` | `teacher_id`, `student_id`, `dataset`, `temperature=2.0`, `alpha=0.5`, `max_steps=500`, `learning_rate=5e-5`, `lora=true`, `output_name` |
| `persona` | `model_id`, `name`, `system_prompt`, `parameters={"temperature":0.8,…}`, `template=null`, `target="ollama"\|"lmstudio"\|"file"` → Modelfile + `ollama create` si dispo, ou preset JSON LM Studio |
| `export` | `model_id`, `target="ollama"\|"lmstudio"\|"gguf"`, `gguf_type="Q8_0"` |

GGUF : nécessite llama.cpp (`convert_hf_to_gguf.py` + `llama-quantize`), détecté via réglage
`llama_cpp_dir` ou PATH ; sinon erreur claire avec instructions.

### Chat de test (avant/après)
* `POST /chat` `{"model_id","messages":[{"role","content"}],"system":null,"max_tokens":512,"temperature":0.7}`
  → **SSE** `text/event-stream` : `data: {"delta":"…"}` … puis `data: {"done":true,"tokens_per_s":float}`.
  Backend : mlx-lm pour MLX/safetensors sur Mac, sinon transformers ; GGUF via Ollama si dispo.
  Le modèle chargé reste en cache (1 seul à la fois, LRU 1).

## 3. Méthodes (notes d'implémentation)

* **Ablitération** (Arditi et al. 2024, « Refusal is mediated by a single direction ») :
  moyennes des activations du flux résiduel au dernier token d'instruction pour prompts
  « harmful » vs « harmless » ; direction r = normalize(mean_h − mean_hl) au calque choisi.
  Orthogonaliser : `W_out ← W_out − r rᵀ W_out` pour embed, `o_proj`, `down_proj` de chaque
  calque (avec `scale`). `norm_preserving` : renormaliser les lignes à leur norme d'origine.
  Recherche auto du calque : évaluer quelques candidats entre 40 % et 80 % de la profondeur
  par score de séparation. Sauvegarde safetensors + tokenizer + config, carte README.
* **Fine-tuning** : MLX (`mlx_lm.lora`, puis `mlx_lm.fuse`) par défaut sur Apple Silicon ;
  torch = peft + trl (SFTTrainer / DPOTrainer) sur MPS. QLoRA = MLX sur modèle quantifié, ou bitsandbytes si CUDA.
* **Fusion** : implémentation maison tenseur par tenseur sur safetensors (streaming, pas tout en RAM) :
  linear, slerp, task_arithmetic, ties, dare_ties. Vérifier architectures/shapes identiques.
* **Quantification** : `mlx_lm.convert -q --q-bits` ; GGUF via llama.cpp.
* **Élagage** : suppression de calques (Gromov et al. 2024) choisis par distance angulaire minimale ;
  ajuster `num_hidden_layers` et réindexer les poids.
* **Distillation** : KL(teacher‖student) à température T + CE, tokenizers identiques requis.
* **Persona / System prompt** : Modelfile Ollama (`FROM`, `SYSTEM`, `PARAMETER`, `TEMPLATE`).
* **Filigranes** : le moteur n'applique jamais de watermark de génération. Aucune fonction de
  « suppression de filigrane » n'est fournie.

## 4. Interface (SwiftUI, macOS 14+)

`NavigationSplitView`, barre latérale :
0. **Recherche** (Hugging Face) — 3 colonnes comme LM Studio : filtres (formats GGUF/MLX/Safetensors,
   « tient sur cet appareil », tri Tendances/Téléchargements/J'aime/Récent) · liste de résultats
   (avatar de l'auteur, nom, résumé, icônes capacités, date relative) · fiche détail (repo copiable,
   téléchargements, likes, mis à jour, PARAMS/ARCH/FORMAT, capacités, « Options de téléchargement »
   avec sélecteur de variant + taille + badge « tient / ne tient pas » + bouton Télécharger qui montre
   la progression en place, dépôts liés, README rendu en Markdown, bouton « Ouvrir sur Hugging Face »).
1. **Bibliothèque** — tableau des modèles (source, format, taille, éditable), filtre/recherche,
   import dossier, téléchargement HF, révéler dans Finder, supprimer (sorties TweakingFace).
2. **Ablitération** · 3. **Fine-tuning** · 4. **Fusion** · 5. **Quantification** ·
6. **Élagage** · 7. **Distillation** · 8. **Persona** (system prompt) — chacun : sélecteur de
   modèle (seulement `editable` sauf Persona/Export), formulaire des paramètres avec aide (ⓘ),
   bouton Lancer → crée un job et bascule vers sa progression.
9. **Chat** — tester un modèle, mode comparaison côte à côte (original vs modifié), streaming.
10. **Tâches** — liste des jobs, progression, logs défilants, annuler, ouvrir le résultat.
11. **Réglages** — langue (Système / Français / English / Español, changement à chaud),
    dossier de sortie, token HF (Keychain côté app), dossier llama.cpp, chemin moteur, port.

Barre d'état en bas : état du moteur (démarrage / prêt / erreur + bouton redémarrer + voir logs).

Localisation : toutes les chaînes via un helper `L("clé")` qui lit
`<lang>.lproj/Localizable.strings` dans le bundle de l'app (ou dans `app/Resources` en dev),
avec repli sur `en`. Clés en anglais pointé, p.ex. `sidebar.library`, `abliterate.run`.

## 5. Icône

Visage jaune rond souriant style emoji, petites cornes rouges de diablotin, sourire malicieux,
fond arrondi macOS (squircle). Dessin **original** (pas de copie du logo Hugging Face).
