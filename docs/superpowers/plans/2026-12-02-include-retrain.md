# Fresh INCLUDE Model, Top-3 Guesses, Calibration — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retrain the ISL word model from raw daskoushik/include videos through the browser's exact landmark pipeline, ship it in `www/`, and add top-3 guesses and prototype calibration (shared + on-device).

**Architecture:** `training/extract_landmarks.py` stores raw MediaPipe output per video. One landmark pipeline (pose EMA, anatomical hand slots, hand EMA, 62 ms sampler, 196-dim features) lives in `www/lib/core.js` and is mirrored in `training/replay.py`; a parity fixture keeps them equal. Training consumes replayed windows shaped like the live 32-frame rolling window and exports the existing int8 `SignBridgeNet-v4` format.

**Tech Stack:** Python 3.12, mediapipe 1.2.3, OpenCV, PyTorch 2.15 CPU; vanilla JS ES modules, node:test; Cloudflare Pages + D1.

**Spec:** `docs/superpowers/specs/2026-12-02-include-retrain-design.md`

## Global Constraints

- Detector options as `www/app.js`: hands `numHands:2`, `.45/.45/.4`; pose `numPoses:1`, `.45/.45/.45`; `.task` files from `www/vendor/`.
- Pose EMA `0.25*prev + 0.75*raw`; hand EMA `0.16*prev + 0.84*raw`; sampler pushes a frame when `now - last >= 62` ms; window 32; inference needs ≥ 14 frames.
- Feature dim 196 (static) / 392 (static + delta); `model.json` `version: 4`, `arch: "SignBridgeNet-v4"`, background label `__background__`.
- Split: seed 42, stratified per word, 70/15/15 by video.
- No AI4Bharat / swaptr inputs anywhere. `dataset/` stays gitignored.
- Calibration data of normal users never leaves the device; only admins upload shared samples via `/api/samples`.
- Prototypes re-rank only when the stabilizer is not confident; never override a locked prediction.

## Review Focus

- Mobile runs no pose (`wantPose && !mobile`): model must classify pose-less windows — training applies pose dropout; test asserts accuracy on pose-dropped test windows is reported.
- One-handed signs with the other hand flickering in/out: replay keeps slot logic identical; parity fixture uses a real clip with hand dropouts.
- Old-format shared samples (63/126 numbers per frame) in D1: client skips them without errors — unit test.
- Model file missing or failing to load: app shows "Loading sign model…" state and no console exceptions — Playwright check.
- Calibration with a single recorded sample of a word: blend must not flip a confident model prediction — unit test.

---

### Task 1: Raw landmark extraction (done, commit)

**Files:** Create `training/extract_landmarks.py`.
- [x] Smoke test 4 videos (25 fps, hands 85–90 %, pose 100 %).
- [ ] Full run over 4,284 videos; `dataset/landmarks/index.json` lists every clip; `failures.txt` empty or retried.
- [ ] Commit.

### Task 2: Shared landmark pipeline + Python replay + parity

**Files:** Modify `www/lib/core.js`, `www/app.js:408-486`; Create `training/replay.py`, `training/make_parity_fixture.py`, `test/replay_fixture.json`; Test `test/core.test.mjs`.

**Interfaces:**
- Produces JS: `createLandmarkPipeline({ sampleMs = 62, window = 32 } = {})` returning `{ step(rawHands, handedness, poseLandmarks, aspect, nowMs) -> { hands:[left|null,right|null], pose|null, feature: Float32Array|null, pushed: boolean }, window(): Float32Array[], reset() }`. `rawHands` = MediaPipe `landmarks` array, `handedness` = MediaPipe `handedness`, `poseLandmarks` = MediaPipe `landmarks` (array of poses) or null.
- Produces Python: `replay_clip(npz, pose_every=1, drop_pose=False) -> np.ndarray (T, 196)` — the sequence of features the browser would push for that clip.
- [ ] Test: `replay parity` — for each fixture clip, JS pipeline features equal fixture features within `1e-4`, same frame count.
- [ ] Move `updateSmoothedPose` + `assignHandsAnatomical` + sampler from `app.js` into `createLandmarkPipeline`; `app.js` calls `pipeline.step` and reads `pipeline.window()`.
- [ ] `replay.py` mirrors it line by line; `make_parity_fixture.py` writes 3 real clips (raw frames + Python features) to `test/replay_fixture.json`.
- [ ] `npm test` passes. Commit.

### Task 3: Training on replayed windows, export, guide

**Files:** Rewrite `training/train_include.py`, `training/make_sign_guide.py`; Delete `training/evaluate_confusion.py` (report folded into training); Modify `training/model.py` only if export needs labels/metrics changes; Output `www/lib/model.json`, `www/lib/model.bin`, `www/lib/signs.json`, `test/model_fixture.json`, `test/stream_fixture.json`, `dataset/reports/train-<date>.json`.

- [ ] Load `index.json`, replay each clip (cached to `dataset/replay_cache.npz`, keyed by file list + replay version).
- [ ] Split seed 42 stratified 70/15/15.
- [ ] Training sample = contiguous window of 14–32 replayed frames ending inside the sign (browser rolling window), with speed warp, jitter, mirror p=0.15, pose dropout p=0.2, pose-hold (pose frozen for 1–5 frames) p=0.3.
- [ ] Background: windows from hand-present frames before the sign's motion starts/after it ends, cross-clip splices, idle jitter.
- [ ] Eval: val/test top-1/top-3 on last-32-frame windows (what the browser sees at sign end), plus pose-dropped test top-1, background rejection, per-word accuracy, top confusions → report JSON.
- [ ] Export int8 model; regenerate fixtures; `npm test` passes (model parity test uses new fixture). Commit.

### Task 4: Top-3 guesses UI

**Files:** Modify `www/app.js` (`handleSequencePrediction`), `www/index.html` (chips container + styles).
- [ ] When stabilizer state is `uncertain` with ≥ 14 frames and top-1 word prob ≥ 0.12, render up to 3 non-background labels as buttons; tap appends to sentence via existing sentence store and clears chips. Hidden when confident/locked or camera off.
- [ ] Playwright: chips render from a stubbed prediction; tapping adds the word. Commit.

### Task 5: Calibration (shared + on-device), old override removed

**Files:** Modify `www/lib/core.js` (embedding output + prototype blend), `www/lib/inference-worker.js`, `www/app.js` (recorder, storage, inference), `functions/api/_lib.js` (`validateSample`), Test `test/core.test.mjs`, `test/api.test.mjs`.

**Interfaces:**
- `predictSequenceModel(model, frames, { returnProbs, returnEmbedding })` adds `embedding: Float32Array` (pooled vector before classifier).
- `blendPrototypes(probs, embedding, prototypes, labels, { minSim = 0.8, weight = 0.5, confident = false }) -> Float32Array` — `prototypes` = `[{ label, embedding }]`; returns `probs` unchanged when `confident` or no prototype reaches `minSim` cosine.
- Sample format v2: `{ id, label, version: 2, frames: number[196][] (≤ 32), updatedAt }`.
- [ ] Tests: blend leaves confident probs unchanged; close prototype raises its label; v1 samples skipped; `validateSample` accepts v2, rejects wrong dims.
- [ ] Remove `predict(samples, features…)` override path; recorder captures `pipeline.window()` frames; worker computes prototype embeddings on init and on change.
- [ ] Commit.

### Task 6: ZLUDA GPU experiment (time-boxed)

- [ ] Install HIP SDK + ROCmLibs gfx1012 + ZLUDA in a scratch venv; run one training epoch; record ms/step and test top-1 vs CPU (same seed). Use only if faster and within 1 point. Result in report.

### Task 7: Verify and document

- [ ] Playwright: page loads, model ready, no console errors, chips and calibration recorder work, mobile viewport.
- [ ] Bump `www/sw.js` cache name; update README numbers. Commit.
