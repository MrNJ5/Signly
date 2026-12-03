"""Train SignBridgeNet-v4 on daskoushik/include videos replayed through the browser's landmark pipeline.

Input: dataset/landmarks/*.npz from extract_landmarks.py. Each clip is replayed (replay.py) in five
variants that cover live conditions: pose every 2/5/8 frames (desktop/mid/low tiers), no pose, mirrored.
Training samples are rolling windows of 14-32 sampled frames, exactly what the browser feeds the model.
Outputs the int8 model (www/lib/model.json/.bin), JS parity fixtures and dataset/reports/train-*.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from extract_landmarks import parse_member
from features import STATIC_DIM, sequence_to_tensor
from model import SignBridgeNet, export_quantized_model
from replay import replay_clip

ROOT = Path(__file__).resolve().parent.parent
LANDMARKS = ROOT / "dataset" / "landmarks"
CACHE = ROOT / "dataset" / "replay_cache.npz"
REPORTS = ROOT / "dataset" / "reports"
OUT_JSON = ROOT / "www" / "lib" / "model.json"
OUT_BIN = ROOT / "www" / "lib" / "model.bin"
OUT_FIXTURE = ROOT / "test" / "model_fixture.json"
OUT_STREAM = ROOT / "test" / "stream_fixture.json"

BG_LABEL = "__background__"
WINDOW = 32
MIN_FRAMES = 14  # app.js waits for 14 sampled frames before predicting
SPLICE_HEAD_MAX = 8  # background transitions show at most this many frames of the next word
# (name, replay kwargs, training sampling weight)
VARIANTS = [
    ("pose2", {"pose_every": 2}, 0.34),
    ("pose5", {"pose_every": 5}, 0.18),
    ("pose8", {"pose_every": 8}, 0.12),
    ("nopose", {"drop_pose": True}, 0.18),
    ("mirror", {"pose_every": 2, "mirror": True}, 0.18),
]
STREAM_WORDS = ["hello", "thank_you", "good_morning", "doctor"]


# ---------------------------------------------------------------- data

def use_zluda_linear() -> None:
    """ZLUDA (AMD GPU) has no cuBLASLt, which bias-fused nn.Linear uses; route through plain matmul."""
    def linear(x, w, b=None):
        y = x.matmul(w.t())
        return y if b is None else y + b
    F.linear = linear


def load_clips() -> list[dict]:
    clips = []
    for f in sorted(LANDMARKS.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as d:
            meta = json.loads(str(d["meta"]))
        info = parse_member(meta["member"])  # re-parse: fixes labels of 'Extra' sub-folders
        if info:
            clips.append({**info, "file": f.name})
    return clips


def _replay_one(file: str) -> list[np.ndarray]:
    with np.load(LANDMARKS / file) as d:
        clip = {k: d[k] for k in ("t_ms", "hands", "hand_label", "pose", "size")}
    return [replay_clip(clip, **kw) for _, kw, _ in VARIANTS]


def _source_digest(files: list[str]) -> str:
    h = hashlib.sha1()
    for name in ("replay.py", "features.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    h.update(json.dumps(VARIANTS).encode())
    h.update("\n".join(files).encode())
    return h.hexdigest()


def build_replay_cache(clips: list[dict], workers: int) -> list[list[np.ndarray]]:
    """Returns feats[variant][clip] -> (T, 196). Cached on disk, keyed by sources + file list."""
    files = [c["file"] for c in clips]
    digest = _source_digest(files)
    if CACHE.exists():
        with np.load(CACHE) as d:
            if str(d["digest"]) == digest:
                out = []
                for v in range(len(VARIANTS)):
                    data, offs = d[f"v{v}"], d[f"o{v}"]
                    out.append([data[offs[i]:offs[i + 1]] for i in range(len(files))])
                print(f"Replay cache hit: {len(files)} clips x {len(VARIANTS)} variants")
                return out
    print(f"Replaying {len(files)} clips x {len(VARIANTS)} variants on {workers} workers...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        per_clip = list(pool.map(_replay_one, files, chunksize=8))
    out = [[pc[v] for pc in per_clip] for v in range(len(VARIANTS))]
    arrays = {"digest": np.asarray(digest)}
    for v, seqs in enumerate(out):
        offs = np.zeros(len(seqs) + 1, dtype=np.int64)
        offs[1:] = np.cumsum([len(s) for s in seqs])
        arrays[f"v{v}"] = np.concatenate(seqs) if offs[-1] else np.zeros((0, STATIC_DIM), np.float32)
        arrays[f"o{v}"] = offs
    np.savez(CACHE, **arrays)
    print(f"Replay done in {time.time() - t0:.0f}s")
    return out


def stratified_split(clips: list[dict], seed: int) -> dict[str, list[int]]:
    by_label = defaultdict(list)
    for i, c in enumerate(clips):
        by_label[c["label"]].append(i)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        idx = sorted(by_label[label], key=lambda i: clips[i]["member"])
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        split["test"] += idx[:n_test]
        split["val"] += idx[n_test:n_test + n_val]
        split["train"] += idx[n_test + n_val:]
    return split


def raised_mask(seq: np.ndarray) -> np.ndarray:
    """Frames where a present hand's wrist is above lowered/resting height (needs pose)."""
    has_pose = seq[:, 195] > 0.5
    left_up = (seq[:, 193] > 0.5) & (seq[:, 183] < 0.9)
    right_up = (seq[:, 194] > 0.5) & (seq[:, 187] < 0.9)
    return has_pose & (left_up | right_up)


def idle_segments(seq: np.ndarray) -> list[np.ndarray]:
    """Real lead-in / lead-out frames with hands visible but lowered."""
    up = np.where(raised_mask(seq))[0]
    if len(up) == 0:
        return []
    segs = [seq[: up[0]], seq[up[-1] + 1:]]
    return [s for s in segs if len(s) >= 6]


def zero_absent(seq: np.ndarray) -> None:
    no_l, no_r = seq[:, 193] < 0.5, seq[:, 194] < 0.5
    seq[no_l, 0:63] = 0.0
    seq[no_l, 126:144] = 0.0
    seq[no_l, 162:164] = 0.0
    seq[no_r, 63:126] = 0.0
    seq[no_r, 144:162] = 0.0
    seq[no_r, 164:166] = 0.0


class WindowDataset(Dataset):
    def __init__(self, feats, clip_ids, labels, mean, std, train: bool, bg_idx: int, bg_ratio: float = 0.12):
        self.feats = feats  # [variant][clip]
        self.clip_ids = clip_ids
        self.labels = labels  # per position in clip_ids
        self.mean, self.std = mean, std
        self.train = train
        self.bg_idx = bg_idx
        self.bg_count = int(len(clip_ids) * bg_ratio) if train else 0
        self.weights = np.array([w for _, _, w in VARIANTS])
        self.weights /= self.weights.sum()
        self.idle = [seg for c in clip_ids for seg in idle_segments(feats[0][c])] if train else []

    def __len__(self) -> int:
        return len(self.clip_ids) + self.bg_count

    def _variant_seq(self, pos: int) -> np.ndarray:
        c = self.clip_ids[pos]
        v = int(np.random.choice(len(VARIANTS), p=self.weights))
        seq = self.feats[v][c]
        return seq if len(seq) else self.feats[0][c]

    def _window(self, seq: np.ndarray) -> np.ndarray:
        """Rolling window like the browser: last <=32 sampled frames ending near the sign's end."""
        n = len(seq)
        if n > MIN_FRAMES:
            end = n - random.randint(0, max(0, int(n * 0.25)))
            end = max(min(n, MIN_FRAMES), end)
        else:
            end = n
        start = max(0, end - WINDOW)
        if end - start > 16 and random.random() < 0.3:
            start += random.randint(0, 6)
        return seq[start:end]

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        if len(seq) >= 8 and random.random() < 0.7:  # signer speed / camera fps differences
            # A third of the speed changes are fast signing (up to ~2.2x), which often fails to lock in the app.
            factor = random.uniform(0.45, 0.75) if random.random() < 0.33 else random.uniform(0.75, 1.35)
            target = max(6, int(round(len(seq) * factor)))
            idx = np.linspace(0, len(seq) - 1, target).round().astype(np.int64)
            seq = seq[idx]
        seq = self._window(seq)
        if len(seq) >= MIN_FRAMES and random.random() < 0.3:
            seq = self._with_previous_sign(seq)
        seq = seq.copy()
        if len(seq) > 10 and random.random() < 0.25:  # single-frame tracking glitch
            t = random.randrange(len(seq))
            side = random.randrange(2)
            seq[t, 193 + side] = 0.0
        if random.random() < 0.8:
            seq[:, :193] += np.random.normal(0.0, 0.02, size=(len(seq), 193)).astype(np.float32)
        zero_absent(seq)
        return seq

    def _with_previous_sign(self, seq: np.ndarray) -> np.ndarray:
        """Continuous signing: the window still holds the end of the previous word. The new word keeps
        >= MIN_FRAMES frames; background splices keep the new word's head at <= SPLICE_HEAD_MAX."""
        other = self._variant_seq(random.randrange(len(self.clip_ids)))
        tail = other[-random.randint(3, 12):]
        steps = random.randint(2, 5)
        alphas = np.linspace(0.2, 0.8, steps, dtype=np.float32)[:, None]
        bridge = (1 - alphas) * tail[-1:] + alphas * seq[:1]
        bridge[:, 193:196] = (bridge[:, 193:196] >= 0.5).astype(np.float32)
        return np.concatenate([tail, bridge, seq])[-WINDOW:]

    def _background(self) -> np.ndarray:
        kind = random.random()
        if kind < 0.35 and self.idle:
            seg = self.idle[random.randrange(len(self.idle))]
            seq = seg[-WINDOW:].copy()
            if len(seq) < MIN_FRAMES:
                seq = np.repeat(seq, math.ceil(MIN_FRAMES / len(seq)), axis=0)[:WINDOW]
            seq[:, :193] += np.random.normal(0.0, 0.01, size=(len(seq), 193)).astype(np.float32)
        elif kind < 0.85:  # tail of one sign + head of another (transition between words)
            a, b = random.sample(range(len(self.clip_ids)), 2)
            while self.labels[a] == self.labels[b]:
                b = random.randrange(len(self.clip_ids))
            fa, fb = self._variant_seq(a), self._variant_seq(b)
            la, lb = min(len(fa), random.randint(5, 14)), min(len(fb), random.randint(3, SPLICE_HEAD_MAX))
            tail, head = fa[-la:], fb[:lb]
            steps = random.randint(3, 6)
            alphas = np.linspace(0.15, 0.85, steps, dtype=np.float32)[:, None]
            bridge = (1 - alphas) * tail[-1:] + alphas * head[:1]
            bridge[:, 193:196] = (bridge[:, 193:196] >= 0.5).astype(np.float32)
            seq = np.concatenate([tail, bridge, head])[-WINDOW:].copy()
        else:  # partial entry/exit fragment of a sign
            fa = self._variant_seq(random.randrange(len(self.clip_ids)))
            k = min(len(fa), random.randint(3, 6))
            frag = fa[:k] if random.random() < 0.5 else fa[-k:]
            seq = np.repeat(frag, max(2, 16 // max(1, k)), axis=0)[:18].copy()
        zero_absent(seq)
        return seq

    def __getitem__(self, idx: int):
        if idx >= len(self.clip_ids):
            seq, y = self._background(), self.bg_idx
        else:
            y = self.labels[idx]
            seq = self._augment(self._variant_seq(idx)) if self.train else last_window(self.feats[0][self.clip_ids[idx]])
        return torch.from_numpy(normalize(seq, self.mean, self.std)), y


def last_window(seq: np.ndarray) -> np.ndarray:
    return seq[-WINDOW:] if len(seq) else np.zeros((1, STATIC_DIM), np.float32)


def normalize(seq: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((sequence_to_tensor(seq, window=WINDOW) - mean) / std, -10.0, 10.0).astype(np.float32)


# ---------------------------------------------------------------- eval

@torch.no_grad()
def predict_batch(model, arrs: list[np.ndarray]) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(arrs), 256):
        out.append(F.softmax(model(torch.from_numpy(np.stack(arrs[i:i + 256]))), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def evaluate(model, feats_v, clip_ids, labels, mean, std, bg_idx, all_labels) -> dict:
    """Last-window accuracy (what the browser sees when the sign ends) + best-window accuracy."""
    probs = predict_batch(model, [normalize(last_window(feats_v[c]), mean, std) for c in clip_ids])
    y = np.asarray(labels)
    word = probs[:, :bg_idx]
    top = np.argsort(-word, axis=1)[:, :3]
    top1 = float((top[:, 0] == y).mean())
    top3 = float(np.mean([y[i] in top[i] for i in range(len(y))]))
    strict = float(((probs.argmax(1) == y)).mean())
    # Best window: the stabilizer locks on any confident window while the sign is performed.
    best_correct = 0
    for k, c in enumerate(clip_ids):
        seq = feats_v[c]
        ends = range(min(len(seq), MIN_FRAMES), len(seq) + 1, 2) if len(seq) >= MIN_FRAMES else [len(seq)]
        p = predict_batch(model, [normalize(seq[max(0, e - WINDOW):e], mean, std) for e in ends])
        p_word = p[:, :bg_idx]
        best = np.unravel_index(np.argmax(p_word), p_word.shape)
        best_correct += int(best[1] == y[k])
    pred = top[:, 0]
    # Macro precision over words the model predicted at least once: how often a shown word is right.
    prec = [float((y[pred == k] == k).mean()) for k in np.unique(pred)]
    per_word = defaultdict(lambda: [0, 0])
    confusions = Counter()
    for i in range(len(y)):
        per_word[all_labels[y[i]]][1] += 1
        if top[i, 0] == y[i]:
            per_word[all_labels[y[i]]][0] += 1
        else:
            confusions[(all_labels[y[i]], all_labels[top[i, 0]])] += 1
    return {
        "clips": len(y),
        "top1": round(top1, 4),
        "strictTop1": round(strict, 4),
        "top3": round(top3, 4),
        "macroPrecision": round(float(np.mean(prec)), 4),
        "bestWindowTop1": round(best_correct / max(1, len(y)), 4),
        "perWord": {w: round(c / t, 3) for w, (c, t) in sorted(per_word.items())},
        "topConfusions": [{"actual": a, "predicted": b, "count": n} for (a, b), n in confusions.most_common(15)],
    }


def stream_eval(model, feats_v, clip_ids, labels, mean, std, bg_idx, seed: int = 7, pairs: int = 400) -> dict:
    """Back-to-back test clips (no pause): is word B recognised (p>=0.5) during its own frames, and
    does any third word (neither A nor B) fire with p>=0.5 anywhere in the pair?"""
    rng = random.Random(seed)
    hit = false = 0
    for _ in range(pairs):
        a, b = rng.sample(range(len(clip_ids)), 2)
        fa, fb = feats_v[clip_ids[a]], feats_v[clip_ids[b]]
        if len(fa) < 4 or len(fb) < 4 or labels[a] == labels[b]:
            continue
        seq = np.concatenate([fa, fb])
        ends = list(range(MIN_FRAMES, len(seq) + 1))
        probs = predict_batch(model, [normalize(seq[max(0, e - WINDOW):e], mean, std) for e in ends])
        top, conf = probs.argmax(1), probs.max(1)
        in_b = np.array([e > len(fa) for e in ends])
        hit += int(np.any(in_b & (top == labels[b]) & (conf >= 0.5)))
        false += int(np.any((top != labels[a]) & (top != labels[b]) & (top != bg_idx) & (conf >= 0.5)))
    n = max(1, pairs)
    return {"pairs": pairs, "secondWordRecognised": round(hit / n, 4), "falseThirdWord": round(false / n, 4)}


def bg_rejection(model, ds: WindowDataset, mean, std, bg_idx, n: int = 400) -> float:
    probs = predict_batch(model, [normalize(ds._background(), mean, std) for _ in range(n)])
    rejected = (probs.argmax(1) == bg_idx) | (probs.max(1) < 0.55)
    return round(float(rejected.mean()), 4)


# app.js DEFAULT_SETTINGS.threshold: keep in step so the app-level checks score what users get.
DEFAULT_STRICTNESS = 0.82


def app_gate(strictness: float = DEFAULT_STRICTNESS) -> dict:
    """app.js stabilizerOverrides(): the strictness slider mapped to stabilizer thresholds."""
    s = max(0.6, min(0.95, strictness))
    return {"conf": 0.28 + (s - 0.60) * 0.95, "marg": 0.08 + (s - 0.60) * 0.40,
            "ent": 2.85 - (s - 0.60) * 2.5, "lock_ms": round(280 + (s - 0.60) * 450)}


def stabilize(probs: np.ndarray, bg_idx: int, prefix: dict[int, set[int]] | None = None, dt: int = 65,
              conf: float = 0.489, marg: float = 0.168, ent: float = 2.3, lock_ms: int = 379,
              alpha: float = 0.45, rearm_ms: int = 2600, replace_ms: int = 2000,
              flush_conf: float = 0.35, flush_marg: float = 0.08, flush_hits: int = 2) -> list[int]:
    """Port of createSignStabilizer (core.js) + the sentence it builds: the words a user would see.
    prefix[x] holds shorter words that x starts like; x committed soon after one replaces it.
    A sign that ends (background, or hands drop at the end of probs) with nothing locked commits its
    strongest candidate if it led >= flush_hits steps with peak >= flush_conf."""
    ema, pend, since, last, last_at, saw, out = None, -1, 0, -1, -1e9, True, []
    seg: dict[int, list] = {}  # label -> [peak, hits] since the last commit or sign end
    committed = False

    def commit(t1: int, now: int) -> None:
        nonlocal last, last_at, saw, committed
        if prefix and out and out[-1] == last and now - last_at <= replace_ms and last in prefix.get(t1, ()):
            out[-1] = t1
        else:
            out.append(t1)
        last, last_at, saw, committed = t1, now, False, True
        seg.clear()

    def end_sign(now: int) -> None:
        nonlocal committed
        if not committed and seg:
            lbl, (peak, hits) = max(seg.items(), key=lambda kv: kv[1][0])
            if hits >= flush_hits and peak >= flush_conf and (lbl != last or saw or now - last_at > rearm_ms):
                commit(lbl, now)
        seg.clear()
        committed = False

    now = 1000
    for i, pr in enumerate(probs):
        now = 1000 + i * dt
        ema = pr.copy() if ema is None else (1 - alpha) * ema + alpha * pr
        t1, t2 = np.argsort(-ema)[:2]
        t1 = int(t1)
        if t1 == bg_idx:
            end_sign(now)
            pend, since, saw = -1, 0, True
            continue
        if ema[t1] - ema[t2] >= flush_marg:
            s = seg.setdefault(t1, [0.0, 0])
            s[0], s[1] = max(s[0], float(ema[t1])), s[1] + 1
        nz = ema[ema > 1e-8]
        if ema[t1] < conf or ema[t1] - ema[t2] < marg or float(-(nz * np.log(nz)).sum()) > ent:
            pend, since, saw = -1, 0, True
            continue
        if t1 != pend:
            pend, since = t1, now
            continue
        if now - since < lock_ms or not (t1 != last or saw or now - last_at > rearm_ms):
            continue
        commit(t1, now)
    end_sign(now + 600)  # hands leave the camera: app.js calls stabilizer.end()
    return out


def clip_window_probs(model, seq: np.ndarray, mean, std) -> np.ndarray:
    ends = range(min(len(seq), MIN_FRAMES), len(seq) + 1)
    return predict_batch(model, [normalize(seq[max(0, e - WINDOW):e], mean, std) for e in ends])


def mine_prefix_words(model, feats_v, clip_ids, labels, mean, std, bg_idx, gate: dict,
                      min_count: int = 2, min_share: float = 0.1) -> dict[int, set[int]]:
    """Compound signs (grandfather = father + ...): on single clips of word x the stabilizer first
    commits a shorter word y, then x. Pairs seen in >= min_count and >= min_share of x's clips."""
    seen, total = Counter(), Counter()
    for c, y in zip(clip_ids, labels):
        total[y] += 1
        words = stabilize(clip_window_probs(model, feats_v[c], mean, std), bg_idx, **gate)
        if y in words:
            for w in set(words[:words.index(y)]) - {y}:
                seen[(y, w)] += 1
    prefix = defaultdict(set)
    for (x, w), n in seen.items():
        if n >= min_count and n / total[x] >= min_share:
            prefix[x].add(w)
    return dict(prefix)


def app_stream_eval(model, feats_v, clip_ids, labels, mean, std, bg_idx, gate: dict,
                    prefix: dict[int, set[int]] | None, seed: int = 7, pairs: int = 1000) -> dict:
    """Back-to-back test clips through the app's stabilizer: how often the sentence gains a word that is
    neither A nor B, and how often A and B both appear."""
    rng = random.Random(seed)
    false = both = rec_b = n = 0
    while n < pairs:
        a, b = rng.sample(range(len(clip_ids)), 2)
        fa, fb = feats_v[clip_ids[a]], feats_v[clip_ids[b]]
        if len(fa) < 4 or len(fb) < 4 or labels[a] == labels[b]:
            continue
        words = stabilize(clip_window_probs(model, np.concatenate([fa, fb]), mean, std), bg_idx, prefix, **gate)
        false += any(w not in (labels[a], labels[b]) for w in words)
        rec_b += labels[b] in words
        both += labels[a] in words and labels[b] in words
        n += 1
    return {"pairs": pairs, "falseWord": round(false / n, 4), "secondWordRecognised": round(rec_b / n, 4),
            "bothWords": round(both / n, 4)}


def load_extra_samples(path: Path, lab: dict[str, int]) -> list[tuple[str, np.ndarray]]:
    """App export (Admin, Export): holistic samples of known words; older 126-value samples are skipped."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for smp in data.get("samples", []) if isinstance(data, dict) else []:
        frames = smp.get("frames") or []
        if smp.get("label") in lab and len(frames) >= 8 and all(len(f) == STATIC_DIM for f in frames):
            out.append((smp["label"], np.asarray(frames, dtype=np.float32)))
    return out


def update_ema(ema_model, model, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--hidden-dim", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42, help="fixed so runs with other --seed share a test set")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--device", default="cpu", help="cpu, cuda (ZLUDA) or dml")
    ap.add_argument("--train-on-val", action="store_true",
                    help="also train on the val split and keep the final EMA weights (val scores become optimistic)")
    ap.add_argument("--extra-samples", type=Path, action="append", default=[],
                    help="app sample export (JSON); train split only, each sample counted 3 times")
    ap.add_argument("--no-export", action="store_true", help="train and report only")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="torch CPU threads")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    clips = load_clips()
    if not clips:
        sys.exit(f"No landmarks in {LANDMARKS}. Run training/extract_landmarks.py first.")
    feats = build_replay_cache(clips, args.workers)
    usable = [i for i in range(len(clips)) if len(feats[0][i]) >= 4]
    if len(usable) < len(clips):
        print(f"Skipping {len(clips) - len(usable)} clips with <4 hand frames")
    clips_u = [clips[i] for i in usable]
    feats = [[fv[i] for i in usable] for fv in feats]

    word_labels = sorted({c["label"] for c in clips_u})
    all_labels = word_labels + [BG_LABEL]
    bg_idx = len(word_labels)
    lab = {l: i for i, l in enumerate(word_labels)}
    y_all = [lab[c["label"]] for c in clips_u]
    display = {c["label"]: c["display"] for c in clips_u} | {BG_LABEL: "Transition"}
    category = {c["label"]: c["category"] for c in clips_u}

    split = stratified_split(clips_u, args.split_seed)
    print(f"Clips: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])} "
          f"classes={len(word_labels)}+bg")
    if args.train_on_val:
        split["train"] = split["train"] + split["val"]
    for path in args.extra_samples:
        extra = load_extra_samples(path, lab)
        for label, seq in extra:
            clips_u.append({"label": label, "member": f"sample:{path.name}:{len(clips_u)}"})
            y_all.append(lab[label])
            # shortcut: one recorded take fills every replay variant (no raw landmarks to re-replay)
            for fv in feats:
                fv.append(seq)
            split["train"] += [len(clips_u) - 1] * 3
        print(f"Extra samples from {path.name}: {len(extra)} used")

    train_windows = [last_window(feats[0][i]) for i in split["train"]]
    stacked = np.concatenate([sequence_to_tensor(w, window=WINDOW) for w in train_windows])
    mean = stacked.mean(0).astype(np.float32)
    std = np.maximum(0.05, stacked.std(0)).astype(np.float32)

    def ds(name, train):
        ids = split[name]
        return WindowDataset(feats, ids, [y_all[i] for i in ids], mean, std, train=train, bg_idx=bg_idx)

    train_ds, val_ds = ds("train", True), ds("val", False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    if args.device == "dml":
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and torch.cuda.get_device_name(device).endswith("[ZLUDA]"):
            use_zluda_linear()
    model = SignBridgeNet(in_dim=STATIC_DIM * 2, hidden_dim=args.hidden_dim, window=WINDOW,
                          num_classes=len(all_labels), num_heads=4, dropout=0.18).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03)
    total = args.epochs * len(train_loader)
    warm = min(5 * len(train_loader), total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=0.08)

    best, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    step_ms = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for x, y in train_loader:
            ts = time.perf_counter()
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            update_ema(ema_model, model, 0.992)
            loss_sum += float(loss.item())
            nb += 1
            step_ms.append((time.perf_counter() - ts) * 1000)
        if epoch % 3 == 0 or epoch == args.epochs:
            cpu_ema = copy.deepcopy(ema_model).to("cpu")
            vm = evaluate(cpu_ema, feats[0], val_ds.clip_ids, val_ds.labels, mean, std, bg_idx, all_labels)
            score = vm["strictTop1"] + vm["top1"]
            if score > best or args.train_on_val:  # no held-out val: keep the latest (final) weights
                best, best_state, best_epoch = score, copy.deepcopy(cpu_ema.state_dict()), epoch
            print(f"Epoch {epoch:3d}/{args.epochs} ({time.time() - t0:.0f}s) loss={loss_sum / nb:.3f} "
                  f"val top1={vm['top1']:.3f} strict={vm['strictTop1']:.3f} top3={vm['top3']:.3f} "
                  f"prec={vm['macroPrecision']:.3f} "
                  f"best@{best_epoch}", flush=True)

    final = SignBridgeNet(in_dim=STATIC_DIM * 2, hidden_dim=args.hidden_dim, window=WINDOW,
                          num_classes=len(all_labels), num_heads=4, dropout=0.18)
    final.load_state_dict(best_state)
    final.eval()
    test_ids = split["test"]
    test_y = [y_all[i] for i in test_ids]
    report = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": args.device,
        "medianStepMs": round(float(np.median(step_ms)), 1),
        "trainSeconds": round(time.time() - t0),
        "bestEpoch": best_epoch,
        "trainOnVal": args.train_on_val,
        "clips": {k: len(v) for k, v in split.items()},
        "numSigns": len(word_labels),
        "val": evaluate(final, feats[0], val_ds.clip_ids, val_ds.labels, mean, std, bg_idx, all_labels),
        "test": evaluate(final, feats[0], test_ids, test_y, mean, std, bg_idx, all_labels),
        "testNoPose": evaluate(final, feats[3], test_ids, test_y, mean, std, bg_idx, all_labels),
        "testPose8": evaluate(final, feats[2], test_ids, test_y, mean, std, bg_idx, all_labels),
        "testMirror": evaluate(final, feats[4], test_ids, test_y, mean, std, bg_idx, all_labels),
        "backgroundRejection": bg_rejection(final, train_ds, mean, std, bg_idx),
        "testStream": stream_eval(final, feats[0], test_ids, test_y, mean, std, bg_idx),
        "strictness": DEFAULT_STRICTNESS,
        "split": {k: [clips_u[i]["member"] for i in v] for k, v in split.items()},
    }
    gate = app_gate()
    train_once = sorted(set(split["train"]))
    prefix = mine_prefix_words(final, feats[0], train_once, [y_all[i] for i in train_once], mean, std, bg_idx, gate)
    report["prefixWords"] = {all_labels[x]: sorted(all_labels[w] for w in ws) for x, ws in sorted(prefix.items())}
    report["testAppStream"] = app_stream_eval(final, feats[0], test_ids, test_y, mean, std, bg_idx, gate, None)
    report["testAppStreamPrefix"] = app_stream_eval(final, feats[0], test_ids, test_y, mean, std, bg_idx, gate, prefix)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rpath = REPORTS / f"train-{datetime.now():%Y%m%d-%H%M}-{args.device}.json"
    rpath.write_text(json.dumps(report, indent=1), encoding="utf-8")
    torch.save({"state": best_state, "mean": mean, "std": std, "labels": all_labels}, rpath.with_suffix(".pt"))
    for k in ("val", "test", "testNoPose", "testPose8", "testMirror"):
        r = report[k]
        print(f"{k:11s} top1={r['top1']:.4f} strict={r['strictTop1']:.4f} top3={r['top3']:.4f} "
              f"prec={r['macroPrecision']:.4f} bestWindow={r['bestWindowTop1']:.4f}")
    print(f"Background rejection: {report['backgroundRejection']:.4f}  median step {report['medianStepMs']} ms")
    print(f"Continuous stream: {report['testStream']}")
    print(f"App stream (strictness {DEFAULT_STRICTNESS}): {report['testAppStream']}")
    print(f"App stream + compound replace: {report['testAppStreamPrefix']}")
    print(f"Compound signs: {report['prefixWords']}")
    weakest = sorted(report["test"]["perWord"].items(), key=lambda kv: kv[1])[:10]
    print("Weakest test words:", weakest)
    print(f"Report: {rpath}")
    if args.no_export:
        return

    metrics = {
        "bestEpoch": best_epoch,
        "trainClips": len(split["train"]), "valClips": len(split["val"]), "testClips": len(test_ids),
        "numSigns": len(word_labels),
        "testTop1": report["test"]["top1"], "testStrictTop1": report["test"]["strictTop1"],
        "testTop3": report["test"]["top3"], "testBestWindowTop1": report["test"]["bestWindowTop1"],
        "testNoPoseTop1": report["testNoPose"]["top1"],
        "transitionRejectRate": report["backgroundRejection"],
        "streamSecondWordRecognised": report["testStream"]["secondWordRecognised"],
        "streamFalseThirdWord": report["testStream"]["falseThirdWord"],
        "appStreamFalseWord": report["testAppStreamPrefix"]["falseWord"],
        "appStreamBothWords": report["testAppStreamPrefix"]["bothWords"],
        "dataset": "daskoushik/include (videos re-extracted with browser MediaPipe tasks)",
    }
    export_quantized_model(final, mean, std, all_labels, display, category, metrics, OUT_JSON, OUT_BIN,
                           prefix_words=report["prefixWords"])
    print(f"Exported {OUT_JSON} + {OUT_BIN} ({OUT_BIN.stat().st_size / 1024:.0f} KB)")

    # JS parity fixture: Python forward pass on real held-out windows.
    samples = []
    for i in test_ids[:12]:
        w = last_window(feats[0][i])
        p = predict_batch(final, [normalize(w, mean, std)])[0]
        samples.append({"actual": clips_u[i]["label"], "predicted": all_labels[int(p.argmax())],
                        "probs": [round(float(v), 5) for v in p], "frames": np.round(w, 6).tolist()})
    OUT_FIXTURE.write_text(json.dumps({"window": WINDOW, "samples": samples}), encoding="utf-8")

    # Continuous stream fixture: held-out clips of four words played back to back.
    frames, words = [], []
    for word in STREAM_WORDS:
        cand = [i for i in test_ids if clips_u[i]["label"] == word]
        if cand:
            frames += np.round(feats[0][cand[0]], 6).tolist()
            words.append(word)
    OUT_STREAM.write_text(json.dumps({"expectedWords": words, "frames": frames}), encoding="utf-8")
    print(f"Fixtures: {OUT_FIXTURE.name}, {OUT_STREAM.name} ({words})")


if __name__ == "__main__":
    main()
