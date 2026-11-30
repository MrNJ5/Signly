# Signly

Browser-based Indian Sign Language (ISL) to speech translator. It runs MediaPipe hand and upper-body pose tracking on-device over WebGL2 and classifies 262 INCLUDE word signs using a quantized `int8` neural network in a Web Worker.

Live deployment: [signly.pages.dev](https://signly.pages.dev)

![Signly Preview](www/icons/signly-og.png)

## Screenshots

| Desktop | Mobile |
| :---: | :---: |
| ![Signly Desktop](docs/desktop.png) | ![Signly Mobile](docs/mobile.png) |

## How it works

Hand and pose landmarks are extracted via MediaPipe (`HandLandmarker` and `PoseLandmarker`) attached to a `WebGL2` `OffscreenCanvas` (`powerPreference: 'high-performance'`), passing `<video>` frames directly to GPU textures and falling back to CPU if `webglcontextlost` fires (`www/lib/gpu.js`).

Sequence classification runs off the main thread in `www/lib/inference-worker.js` using `SignBridgeNet-v4` (`www/lib/model.json` and `www/lib/model.bin`, `1.55 MB` quantized `int8` weights). The model covers 262 INCLUDE signs plus a `__background__` class (`97.43%` top-1 on the official `AI4Bharat/INCLUDE` test split). EMA probability smoothing, margin gating, and Shannon entropy filtering keep transitional hand movements from triggering false intermediate words.

The UI includes a searchable 262-sign reference guide with 60 fps interpolated skeleton playback (`0.4x`, `0.65x`, `1x`), Web Speech API output, sentence controls (`Copy`, `Undo`, `Clear`), a Hearing Partner Reply modal (speech-to-text or typed text), and offline PWA caching (`www/sw.js`). Optional Cloudflare D1 endpoints under `functions/api/` handle custom sample sync and user sessions.

## Repository layout

```text
www/
  index.html, app.js        UI, camera capture, Sign Guide
  lib/core.js               196-dim holistic features, stabilizer, sentence store
  lib/gpu.js                WebGL2 GPU probe, context-loss recovery, mobile sizing
  lib/inference-worker.js   Worker wrapper for sequence model inference
  lib/model.json, model.bin Quantized int8 INCLUDE model
  lib/signs.json            262-sign guide keyframes and instructions
  vendor/                   Bundled MediaPipe WASM and task models
  sw.js                     Offline service worker
functions/api/              Cloudflare Pages Functions (samples, auth, OAuth)
migrations/                 D1 SQLite schema
training/                   INCLUDE download, feature extraction, training, guide export
test/                       node:test unit, parity, GPU, and stream suites
```

## Development

```bash
npm test                    # 34 unit, parity, GPU, and continuous stream tests
npm run serve               # Static server on http://localhost:8000
npm run dev                 # Cloudflare Pages + D1 local dev on http://localhost:8788
npm run deploy:cloudflare   # Deploy www/ to Cloudflare Pages
```

## Model training

```bash
uv venv training/.venv --python 3.12
uv pip install --python training/.venv/Scripts/python.exe numpy pandas pyarrow scikit-learn torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

training/.venv/Scripts/python.exe training/download_include.py
training/.venv/Scripts/python.exe training/train_include.py
training/.venv/Scripts/python.exe training/make_sign_guide.py
training/.venv/Scripts/python.exe training/evaluate_confusion.py
```

Dataset: [AI4Bharat/INCLUDE](https://github.com/AI4Bharat/INCLUDE) / [Kaggle INCLUDE](https://www.kaggle.com/datasets/daskoushik/include) holistic landmarks.
