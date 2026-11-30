# Signly

Real-time Indian Sign Language (ISL) to speech translator running in the browser. Tracks two hands and upper-body pose on-device with MediaPipe (`WebGL2` GPU delegate) and classifies 262 INCLUDE word signs via a quantized `int8` neural network in a Web Worker.

**Live:** [signly.pages.dev](https://signly.pages.dev)

![Signly Preview](www/icons/signly-og.png)

## Screenshots

| Desktop | Mobile |
| :---: | :---: |
| ![Signly Desktop](docs/desktop.png) | ![Signly Mobile](docs/mobile.png) |

## Overview

- **On-device vision & GPU pipeline** — MediaPipe `HandLandmarker` and `PoseLandmarker` bound to a `high-performance` `WebGL2` `OffscreenCanvas` with zero-copy `<video>` texture uploads and automatic `webglcontextlost` CPU fallback (`www/lib/gpu.js`).
- **INCLUDE word model (`SignBridgeNet-v4`)** — 262 ISL signs plus a `__background__` transition-rejection class (`97.43%` top-1 on the official `AI4Bharat/INCLUDE` test split). Quantized `int8` weights (`1.55 MB` `model.bin`) run inside `www/lib/inference-worker.js`.
- **Continuous stabilization** — EMA probability smoothing, margin gating, and Shannon entropy checks prevent false intermediate words between signs.
- **Interactive Sign Guide** — Searchable 262-sign reference with 60 fps interpolated skeleton animations, playback speed controls (`0.4x`, `0.65x`, `1x`), mirror toggle, and step-by-step instructions.
- **Two-way conversation & offline PWA** — Speech synthesis (`Auto-speak`), sentence builder (`Copy`, `Undo`, `Clear`), Hearing Partner Reply modal (speech-to-text / typed), and offline caching via `www/sw.js`.
- **Optional Cloudflare D1 sync** — Admin custom sign recording, edit/delete, JSON import/export, and auth endpoints under `functions/api/`.

## Project Structure

```text
www/
  index.html, app.js        Responsive UI, camera loop, Sign Guide
  lib/core.js               196-dim holistic features, stabilizer, sentence store
  lib/gpu.js                WebGL2 GPU probe, context-loss guards, mobile sizing
  lib/inference-worker.js   Off-thread sequence model inference
  lib/model.json, model.bin Quantized int8 INCLUDE model
  lib/signs.json            262-sign guide keyframes and instructions
  vendor/                   Bundled MediaPipe WASM & task models
  sw.js                     Offline service worker
functions/api/              Cloudflare Pages Functions (samples, auth, OAuth)
migrations/                 D1 SQLite schema
training/                   INCLUDE download, feature extraction, training, guide export
test/                       node:test unit, parity, GPU, and stream suites
```

## Development & Testing

```bash
npm test                    # Run all 34 unit, parity, GPU, and stream tests
npm run serve               # Local static server (http://localhost:8000)
npm run dev                 # Cloudflare Pages + D1 local dev (http://localhost:8788)
npm run deploy:cloudflare   # Deploy www/ to Cloudflare Pages
```

## Reproducing the Model

```bash
uv venv training/.venv --python 3.12
uv pip install --python training/.venv/Scripts/python.exe numpy pandas pyarrow scikit-learn torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

training/.venv/Scripts/python.exe training/download_include.py
training/.venv/Scripts/python.exe training/train_include.py
training/.venv/Scripts/python.exe training/make_sign_guide.py
training/.venv/Scripts/python.exe training/evaluate_confusion.py
```

Dataset: [AI4Bharat/INCLUDE](https://github.com/AI4Bharat/INCLUDE) / [Kaggle INCLUDE](https://www.kaggle.com/datasets/daskoushik/include) via holistic landmarks.
