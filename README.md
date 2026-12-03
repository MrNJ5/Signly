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

Sequence classification runs off the main thread in `www/lib/inference-worker.js` using `SignBridgeNet-v4` (`www/lib/model.json` and `www/lib/model.bin`, `1.55 MB` quantized `int8` weights). The model covers 262 INCLUDE signs plus a `__background__` class. It is trained on the raw [daskoushik/include](https://www.kaggle.com/datasets/daskoushik/include) videos, re-tracked with the same MediaPipe task files and replayed through the same landmark pipeline (`createLandmarkPipeline` in `core.js`, mirrored by `training/replay.py`) that runs live. It is trained on the train and validation splits (3,656 clips). On the held-out 15% test split (616 clips) it scores `96.9%` top-1, `98.5%` top-3 and `97.5%` macro precision (`95.0%` with no pose), and rejects `100%` of transition windows. When a longer sign starts like a shorter word (grandfather starts as father), the longer word replaces the shorter one if it locks within 2 s; training mines these pairs into `model.json` (`prefixWords`). A quick sign that ends (hands drop or a transition starts) before it is held long enough to lock still commits its strongest candidate if it led for at least two predictions with a peak of at least `0.35`. Measured on held-out test clips at the default strictness (82, adjustable only in Admin settings): single signs lock `92%` of the time (`83%` without the end-of-sign commit); on 1,000 back-to-back pairs both words appear in `86%` (`74%`) and a wrong word in `7.2%` (`4.6%`); signed at double speed, both words appear in `41%` (`4%`). Training augments signing speed up to about 2.2x. EMA probability smoothing, margin gating, and Shannon entropy filtering keep transitional hand movements from triggering false intermediate words.

The UI includes a searchable 262-sign reference guide: an animated landmark skeleton (head, shoulders and the tracked elbows as an outline; hands as outlined bones with a tinted palm, joint dots and white fingertips) follows each sign's landmarks with spline-smoothed 60 fps playback (`0.4x`, `0.65x`, `1x`) and a handshape close-up, Web Speech API output, sentence controls (`Copy`, `Undo`, `Clear`), a Hearing Partner Reply modal (speech-to-text or typed text), and offline PWA caching (`www/sw.js`). When the model is unsure it shows up to three tappable guesses. **Teach a sign** records a word in the user's own style; recordings re-rank the model only when it is unsure (`blendPrototypes`). Admin recordings sync to a shared Cloudflare D1 library under `functions/api/`; other users' recordings stay on their device.

## Repository layout

```text
www/
  index.html, app.js        UI, camera capture, Sign Guide
  lib/core.js               196-dim holistic features, stabilizer, sentence store
  lib/gpu.js                WebGL2 GPU probe, context-loss recovery, mobile sizing
  lib/inference-worker.js   Worker wrapper for sequence model inference
  lib/model.json, model.bin Quantized int8 INCLUDE model
  lib/signs.json            262-sign guide index (names, categories, instructions)
  lib/signs/<word>.json     each sign's keyframes, loaded when the sign is opened
  vendor/                   Bundled MediaPipe WASM and task models
                            (the app downloads the .task.gz copies, ~25% smaller; after
                            changing a .task model run: gzip -9 -n -k -f www/vendor/<name>.task)
  sw.js                     Offline service worker
functions/api/              Cloudflare Pages Functions (samples, auth, OAuth)
migrations/                 D1 SQLite schema
training/                   INCLUDE download, feature extraction, training, guide export
test/                       node:test unit, parity, GPU, and stream suites
```

## Development

```bash
npm test                    # unit, JS/Python parity, GPU, and continuous stream tests
npm run serve               # Static server on http://localhost:8000
npm run dev                 # Cloudflare Pages + D1 local dev on http://localhost:8788
npm run deploy:cloudflare   # Deploy www/ to Cloudflare Pages
```

## Model training

```bash
uv venv training/.venv --python 3.12
uv pip install --python training/.venv/Scripts/python.exe numpy torch mediapipe --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 1. Download the 56.8 GB zip once (resumable) into dataset/raw/include.zip
curl -L -C - -o dataset/raw/include.zip https://www.kaggle.com/api/v1/datasets/download/daskoushik/include
# 2. Raw MediaPipe landmarks per video -> dataset/landmarks/ (resumable; --source kaggle streams instead)
training/.venv/Scripts/python.exe training/extract_landmarks.py
# 3. Train (seeded 70/15/15 split), export www/lib/model.*, write dataset/reports/train-*.json
#    On the AMD RX 5500M (default here, ~9 min): see "GPU training" below
#    Compare configs without --train-on-val (val picks the checkpoint), then ship with it:
#    it adds the val clips to training and keeps the final weights (+1.5 points test top-1)
powershell -File training/train_gpu.ps1 --train-on-val --seed 7
#    CPU fallback (~20 min)
training/.venv/Scripts/python.exe training/train_include.py
# 4. Sign guide and JS parity fixture
training/.venv/Scripts/python.exe training/make_sign_guide.py
training/.venv/Scripts/python.exe training/make_parity_fixture.py
```

To teach words the model confuses, sign in as admin and record each 2-3 times (menu, Admin settings, Record a sign), export them (Admin settings, Export) and add `--extra-samples path/to/signbridge-samples-YYYY-MM-DD.json` to the train command. Recorded samples go to the train split only, never val or test, and each counts three times. Samples from before holistic tracking (126 values per frame) are skipped. The continuous-signing check confuses these pairs most: dress/clothing, time/soap, page/sign/key, kitchen/bathroom and grandmother/mother.

Retraining only needs `dataset/landmarks/` (231 MB). The zip is needed again only when landmark extraction changes; without it, `extract_landmarks.py --source kaggle` reads single videos from the remote zip.

### GPU training (AMD RX 5500M via ZLUDA)

ROCm has no official RDNA1 (gfx1012) support, so training runs CUDA PyTorch through [ZLUDA](https://github.com/lshqqytiger/ZLUDA) on the HIP SDK. Measured: 24.7 ms/step vs 126.8 ms on CPU, same accuracy (94.6% vs 94.8% test top-1). Setup (both folders are gitignored):

1. Install AMD HIP SDK 6.2 (HIP SDK only, not the PRO driver).
2. `training/.zluda/zluda/`: ZLUDA release `rel.5e717459…` asset `ZLUDA-windows-rocm6-amd64.zip` (links `amdhip64_6.dll`; 3.9.6+ needs HIP 7).
3. `training/.zluda/rocblas-gfx1012/`: `rocblas.dll` plus `rocblas/library/` from ROCmLibs "gfx1010-xnack-gfx1011-xnack-gfx1012-xnack- for hip sdk 6.2.4". Program Files stays untouched; `ROCBLAS_TENSILE_LIBPATH` points here.
4. `training/.venv-zluda/`: `uv venv -p 3.12`, `torch==2.7.1+cu118` from the cu118 index, then copy ZLUDA's `cublas.dll`, `cusparse.dll`, `nvrtc.dll`, `cufft.dll` over `torch/lib/cublas64_11.dll`, `cusparse64_11.dll`, `nvrtc64_112_0.dll`, `cufft64_10.dll`, and add a `zluda_dlls.pth` that calls `os.add_dll_directory` for the ZLUDA, rocBLAS and HIP `bin` folders.

`train_include.py` detects the `[ZLUDA]` device and swaps `F.linear` for a plain matmul, since ZLUDA has no cuBLASLt. The first run compiles kernels (~25 min, cached in `%LOCALAPPDATA%\ZLUDA`).
