# Fresh INCLUDE model, top-3 guesses, personal calibration — design

Date: 2026-12-02. Status: approved by user 2026-12-02.

## Intent

The live translator shows wrong words for most signs. The user wants all previous trained artifacts and
AI4Bharat/swaptr-derived files gone, and a fresh model trained only from the raw videos of
<https://www.kaggle.com/datasets/daskoushik/include>, integrated into the Signly Translator (`www/`),
checked with Playwright. Two features were approved: show the top 3 guesses when unsure, and personal
calibration from the user's own recorded signs. Training should use the user's hardware sensibly.

Most likely root cause of the wrong words: the old model was trained on landmarks from the legacy
MediaPipe Holistic tracker (swaptr mirror), while the browser uses `HandLandmarker` + `PoseLandmarker`
plus its own hand-slot assignment, smoothing and 62 ms frame sampling. Train and live inputs did not match.

## Goals

1. Data: resumable download of the full zip (56.8 GB, 4,284 videos, ~263 words) to
   `dataset/raw/include.zip`; landmark extraction into `dataset/landmarks/` (one file per video, resumable).
2. Extraction replays the browser's frame pipeline exactly: same `.task` model files from `www/vendor/`,
   same detector options as `www/app.js` (`numHands:2`, confidences .45/.45/.4 hands, .45 pose), VIDEO mode
   with real timestamps, same pose smoothing, same `assignHandsAnatomical` slot logic and 0.16/0.84
   landmark EMA, same `extractHolisticFrameFeatures`, same ≥62 ms sampling into a 32-frame window.
3. Split: seeded, stratified per word, 70/15/15 by video. No external split files.
4. Training on CPU (decided default), with per-word accuracy + confusion report; export the existing
   int8 `SignBridgeNet-v4` format (`www/lib/model.json`/`model.bin`) so the JS inference engine in
   `core.js` stays unchanged. Regenerate `www/lib/signs.json` (sign guide) from the new landmarks.
5. Parity test: Python feature pipeline == `core.js` pipeline on a recorded fixture of raw MediaPipe
   outputs (tolerance 1e-4), run under `npm test`.
6. Top-3 guesses: when the stabilizer is not confident, show the 3 most likely words as tappable chips;
   tapping one appends it to the sentence. Confident predictions behave as today.
7. Personal calibration: the user records a few repetitions of any sign; the app stores the holistic
   window and the model's pooled embedding on-device (IndexedDB) and blends nearest-prototype similarity
   with model probabilities at inference. Instant, no training loop, private to the device.
8. Zip lifecycle: keep `include.zip` until the user confirms on camera the model is good, then delete it
   on their say. Extractor also accepts a remote source (HTTP range reads of the Kaggle zip) so later
   re-extraction works without a full local copy.
9. GPU experiment (time-boxed, parallel, non-blocking): HIP SDK + community ROCmLibs for gfx1012 +
   ZLUDA, benchmark one training step. Use it only if it runs the real model faster than CPU and gives
   the same accuracy; otherwise record the result and keep CPU.
10. Verify the page with Playwright: model loads, no console errors, top-3 chips and calibration flow work.

## Non-goals

- Guaranteeing zero errors on unseen signers (not achievable; calibration is the mitigation).
- Server-side fine-tuning or uploading user calibration data.
- Changing the model architecture or JS inference engine unless accuracy demands it.
- New words beyond the dataset's classes.

## Anti-goals

- Any remaining dependency on AI4Bharat split files or the swaptr mirror.
- A Python feature path that silently diverges from the browser (parity test must fail loudly).
- Calibration that overrides confident model predictions with a weak prototype match.

## Constraints

- Hardware: Ryzen 5 5600H (6C/12T), 23.4 GB RAM, RX 5500M 4 GB (gfx1012, no official ROCm/CUDA;
  DirectML crashed on this model), 129 GB free disk.
- MediaPipe Python on Windows is CPU-only; extraction parallelism ≈ 10 workers.
- Download ≈ 5 MB/s measured, ≈ 3 h.
- `dataset/` is gitignored; trained artifacts in `www/lib/` are committed.

## Approaches considered

- Data: (A) stream videos from the remote zip and discard; (B) full local download. **Picked: hybrid**
  (user's call) — full local download for the first trainings, delete after a confirmed-good model,
  remote streaming for later re-extraction. Retraining never needs videos, only landmarks.
- GPU: ROCm on Windows/WSL unsupported for gfx1012; WSL2 cannot start (virtualization off); native Linux
  override is unreliable on RDNA1. **Picked: CPU training + route-2 ZLUDA experiment in parallel** (user's call).
- Calibration: (a) on-device embedding prototypes; (b) offline Python fine-tune and redeploy.
  **Picked (a)** — my call: instant, per-user, private, no server work; (b) improves only the shared model.

## Calls made after builder review (author's calls, user may override)

- Live config: the browser pipeline varies by perf tier (`perf.detectorMax` downscale, `poseEvery` 1–5).
  Extraction runs at full detector resolution with pose every frame; training augments by randomly
  holding pose for 1–5 sampled frames and jittering landmarks, so all tiers are covered.
- Success: held-out test top-1 reported per word; acceptance is the user's live camera check on a
  list of ~20 everyday signs. Split stays by video (INCLUDE file names carry no signer id), so the
  test score is optimistic for new signers; calibration is the mitigation. GPU experiment counts as
  "same accuracy" when test top-1 is within 1 point of the CPU run with the same seed.
- `__background__` class kept (stabilizer in `core.js` depends on it). Negatives come from idle
  lead-in/lead-out frames of each video plus synthetic windows spanning the end of one clip and the
  start of another.
- Purge: `test/model_fixture.json` and `test/stream_fixture.json` regenerated from the new model;
  `training/train_include.py`, `features.py`, `make_sign_guide.py`, `evaluate_confusion.py` rewritten
  to read `dataset/landmarks/`; README numbers updated from the new run.
- Python `mediapipe` pinned to the newest 0.10.x; the same `.task` files are used, and the parity
  fixture catches pipeline divergence.

## Shared sample library (user decision: option B, with backup first)

- Backup first: git tag `backup/custom-samples-v1` on the last commit with the hand-shape override, and
  a remote D1 export of the `samples` table to `dataset/backup/samples-<date>.sql` (gitignored).
- The hand-only kNN override (`www/app.js` `predict(samples, …)` path, quality ≥ 52) is removed.
- The shared library becomes the calibration format: each sample stores holistic 196-dim frames
  (window of 32 at 62 ms) plus label. Admin-recorded shared samples and the user's own on-device samples
  both feed the prototype blend; prototype embeddings are computed client-side by the model, so samples
  stay valid when the model is retrained. Shared samples upload only from admin (existing `/api/samples`
  auth); a normal user's calibration stays on-device in IndexedDB.
- Prototypes never override a confident model prediction; they re-rank only when the model is unsure.
- Old-format rows (63/126-number frames) are skipped by the client, not deleted; `validateSample`
  accepts the new 196-dim frames.

## Left to the builder

Hyperparameters and augmentation; exact blend weight and distance threshold for calibration prototypes
(tuned so prototypes only win on close matches); how the existing hand-only custom-sample recorder UI is
reused or replaced by the calibration recorder; chip layout matching the current UI.
