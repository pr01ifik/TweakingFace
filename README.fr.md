[English](README.md) · **Français** · [Español](README.es.md)

<p align="center">
  <img src="assets/icon/icon_1024.png" alt="TweakingFace" width="180">
</p>

<h1 align="center">TweakingFace</h1>

TweakingFace est une application macOS native pour modifier des grands modèles de langage **locaux**. Choisissez un modèle que vous possédez déjà, changez son comportement, puis comparez le résultat à l'original dans un chat côte à côte, le tout sur votre Mac.

L'interface est disponible en anglais, en français et en espagnol.

## Captures d'écran

<p align="center">
  <img src="docs/screenshots/model-search.png" alt="Recherche de modèles : parcourir et télécharger depuis Hugging Face" width="900"><br>
  <em>Recherche de modèles : parcourir et télécharger depuis Hugging Face</em>
</p>

<p align="center">
  <img src="docs/screenshots/library.png" alt="Bibliothèque : tous vos modèles locaux, modifiables en un clic" width="900"><br>
  <em>Bibliothèque : tous vos modèles locaux, modifiables en un clic</em>
</p>

<p align="center">
  <img src="docs/screenshots/abliteration.png" alt="Réglages de l'ablitération" width="900"><br>
  <em>Réglages de l'ablitération</em>
</p>

## Fonctionnalités

- **Ablitération** : retire la direction de refus des poids pour que le modèle réponde à un éventail plus large de demandes.
- **Fine-tuning** : entraîne le modèle sur vos propres données avec SFT, LoRA, QLoRA ou DPO (optimisation des préférences).
- **Fusion** : combine deux modèles compatibles ou plus en un seul jeu de poids.
- **Quantification** : convertit un modèle en MLX ou GGUF à une précision plus faible, pour économiser mémoire et espace disque.
- **Élagage de couches** : supprime les blocs de couches qui contribuent le moins, pour alléger et accélérer le modèle.
- **Distillation** : entraîne un petit modèle élève à imiter un modèle plus grand.
- **Persona / prompt système** : rédige un prompt système ou un personnage et l'intègre au flux de discussion.
- **Comparaison dans le chat** : teste un modèle, ou fait tourner l'original et la version modifiée côte à côte, avec une réponse en streaming.

## Sources de modèles prises en charge

- **Ollama** : les modèles déjà téléchargés dans votre bibliothèque Ollama locale.
- **LM Studio** : les modèles présents dans votre dossier LM Studio.
- **Hugging Face** : les modèles du cache Hugging Face local, ou téléchargés depuis le Hub via l'application.
- **Dossiers locaux** : tout dossier de modèle que vous importez.

Par défaut, les résultats sont écrits dans `~/TweakingFace/models/<nom>/`, et peuvent être publiés dans LM Studio.

## Prérequis

- Un Mac Apple Silicon (M1 ou plus récent)
- macOS 14 (Sonoma) ou plus récent
- [uv](https://docs.astral.sh/uv/) pour le moteur Python
- Optionnel : [llama.cpp](https://github.com/ggerganov/llama.cpp) pour la conversion et la quantification GGUF
- Optionnel : [Ollama](https://ollama.com) comme source de modèles

## Compilation

Pour produire un bundle d'application autonome :

```sh
scripts/build_app.sh
```

L'application est créée dans `build/TweakingFace.app`.

## Lancement en développement

L'application démarre elle-même le moteur Python, mais vous pouvez aussi lancer chaque partie à la main.

Démarrez le moteur (écoute sur `127.0.0.1:8765` par défaut) :

```sh
cd engine && uv run tweakingface-engine
```

Dans un autre terminal, lancez l'application :

```sh
cd app && swift run
```

## Organisation du projet

```
TweakingFace/
├── app/                  Interface SwiftUI (Swift Package, macOS 14+)
├── engine/               Moteur Python (uv, FastAPI sur 127.0.0.1)
├── assets/icon/          Sources de l'icône (PNG et AppIcon.icns)
├── scripts/build_app.sh  Assemble TweakingFace.app
├── docs/SPEC.md          Spécification technique
├── README.md             English
├── README.fr.md          Français
└── README.es.md          Español
```

## Usage responsable

Ne modifiez que des modèles dont la licence l'autorise. Beaucoup de modèles limitent le fine-tuning, la redistribution ou la suppression des comportements de sécurité, et certaines licences l'interdisent purement et simplement. Vous êtes responsable des modèles que vous modifiez, de leur utilisation et des résultats qu'ils produisent.
