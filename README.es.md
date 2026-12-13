[English](README.md) · [Français](README.fr.md) · **Español**

<p align="center">
  <img src="assets/icon/icon_1024.png" alt="TweakingFace" width="180">
</p>

<h1 align="center">TweakingFace</h1>

TweakingFace es una aplicación nativa para macOS que permite modificar modelos de lenguaje grandes **locales**. Elige un modelo que ya tienes, cambia su comportamiento y compara el resultado con el original en un chat lado a lado, todo en tu Mac.

La interfaz está disponible en inglés, francés y español.

## Capturas de pantalla

<p align="center">
  <img src="docs/screenshots/model-search.png" alt="Buscar modelos: explorar y descargar desde Hugging Face" width="900"><br>
  <em>Buscar modelos: explorar y descargar desde Hugging Face</em>
</p>

<p align="center">
  <img src="docs/screenshots/library.png" alt="Biblioteca: todos tus modelos locales, modificables con un clic" width="900"><br>
  <em>Biblioteca: todos tus modelos locales, modificables con un clic</em>
</p>

<p align="center">
  <img src="docs/screenshots/abliteration.png" alt="Ajustes de abliteración" width="900"><br>
  <em>Ajustes de abliteración</em>
</p>

## Funcionalidades

- **Ablitación**: elimina de los pesos la dirección responsable de las negativas, para que el modelo responda a un abanico más amplio de peticiones.
- **Fine-tuning**: entrena el modelo con tus propios datos mediante SFT, LoRA, QLoRA o DPO (optimización de preferencias).
- **Fusión**: combina dos o más modelos compatibles en un único conjunto de pesos.
- **Cuantización**: convierte un modelo a MLX o GGUF con una precisión menor, para ahorrar memoria y disco.
- **Poda de capas**: elimina los bloques de capas que menos aportan, para reducir el tamaño y acelerar el modelo.
- **Destilación**: entrena un modelo alumno más pequeño para que imite a un modelo maestro más grande.
- **Persona / prompt de sistema**: redacta un prompt de sistema o una persona e incorpórala al flujo de chat.
- **Comparación en chat**: prueba un modelo, o ejecuta el original y la versión modificada lado a lado, con respuesta en streaming.

## Fuentes de modelos compatibles

- **Ollama**: los modelos que ya descargaste en tu biblioteca local de Ollama.
- **LM Studio**: los modelos de tu carpeta de LM Studio.
- **Hugging Face**: los modelos de tu caché local de Hugging Face, o descargados desde el Hub desde la app.
- **Carpetas locales**: cualquier carpeta de modelo que importes.

Por defecto, los resultados se guardan en `~/TweakingFace/models/<nombre>/` y pueden publicarse en LM Studio.

## Requisitos

- Mac con Apple Silicon (M1 o posterior)
- macOS 14 (Sonoma) o posterior
- [uv](https://docs.astral.sh/uv/) para el motor de Python
- Opcional: [llama.cpp](https://github.com/ggerganov/llama.cpp) para la conversión y cuantización GGUF
- Opcional: [Ollama](https://ollama.com) como fuente de modelos

## Compilación

Para generar el paquete de la aplicación:

```sh
scripts/build_app.sh
```

La aplicación se crea en `build/TweakingFace.app`.

## Ejecución en desarrollo

La aplicación inicia por sí misma el motor de Python, pero también puedes lanzar cada parte por separado.

Inicia el motor (escucha en `127.0.0.1:8765` por defecto):

```sh
cd engine && uv run tweakingface-engine
```

En otra terminal, inicia la aplicación:

```sh
cd app && swift run
```

## Estructura del proyecto

```
TweakingFace/
├── app/                  Interfaz SwiftUI (Swift Package, macOS 14+)
├── engine/               Motor Python (uv, FastAPI en 127.0.0.1)
├── assets/icon/          Fuentes del icono (PNG y AppIcon.icns)
├── scripts/build_app.sh  Genera TweakingFace.app
├── docs/SPEC.md          Especificación técnica
├── README.md             English
├── README.fr.md          Français
└── README.es.md          Español
```

## Uso responsable

Modifica solo modelos cuya licencia lo permita. Muchos modelos restringen el fine-tuning, la redistribución o la eliminación de comportamientos de seguridad, y algunas licencias lo prohíben directamente. Tú eres responsable de los modelos que modifiques, de cómo los uses y de las salidas que produzcan.
