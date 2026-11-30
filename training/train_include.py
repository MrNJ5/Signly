"""Train SignBridgeNet-v4 on INCLUDE holistic landmarks + anti-mixing transition negatives."""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from features import DEFAULT_ASPECT, STATIC_DIM, extract_frame_features, sequence_to_tensor
from model import SignBridgeNet, export_quantized_model

ROOT = Path(__file__).resolve().parent.parent
DATASET_NPZ = ROOT / "dataset" / "include_holistic.npz"
DATASET_META = ROOT / "dataset" / "include_meta.json"
CACHE_FEATS = ROOT / "dataset" / "include_features_v4.npz"
OUT_JSON = ROOT / "www" / "lib" / "model.json"
OUT_BIN = ROOT / "www" / "lib" / "model.bin"
OUT_FIXTURE = ROOT / "test" / "model_fixture.json"

BG_LABEL = "__background__"


def mirror_pose_and_hands(
    pose: np.ndarray, lh: np.ndarray, rh: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally mirror raw (T, 33, 3), (T, 21, 3), (T, 21, 3) landmarks."""
    p = pose.copy()
    p[:, :, 0] = 1.0 - p[:, :, 0]
    # Swap symmetric MediaPipe pose pairs
    for a, b in ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)):
        tmp = p[:, a, :].copy()
        p[:, a, :] = p[:, b, :]
        p[:, b, :] = tmp

    l2 = rh.copy()
    r2 = lh.copy()
    l2[:, :, 0] = 1.0 - l2[:, :, 0]
    r2[:, :, 0] = 1.0 - r2[:, :, 0]
    return p, l2, r2


def extract_clip_features(pose: np.ndarray, lh: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Convert raw clip landmarks into valid active (T_valid, 196) float32 array."""
    feats = []
    for t in range(pose.shape[0]):
        f = extract_frame_features(lh[t], rh[t], pose[t], aspect=DEFAULT_ASPECT)
        if f is not None:
            feats.append(f)
    if not feats:
        return np.zeros((0, STATIC_DIM), dtype=np.float32)
    return np.stack(feats, axis=0).astype(np.float32)


def build_feature_cache() -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    if CACHE_FEATS.exists() and DATASET_META.exists():
        meta = json.loads(DATASET_META.read_text(encoding="utf-8"))
        data = np.load(CACHE_FEATS)
        offsets = data["offsets"]
        raw_feats = data["feats"]
        mir_feats = data["mir_feats"]
        clips_meta = meta["clips"]
        if len(offsets) - 1 == len(clips_meta):
            orig = [raw_feats[offsets[i] : offsets[i + 1]] for i in range(len(clips_meta))]
            mir = [mir_feats[offsets[i] : offsets[i + 1]] for i in range(len(clips_meta))]
            return orig, mir, clips_meta

    print("Building holistic v4 feature cache from dataset/include_holistic.npz...")
    meta = json.loads(DATASET_META.read_text(encoding="utf-8"))
    raw = np.load(DATASET_NPZ)
    pose_all = raw["pose"].astype(np.float32)
    lh_all = raw["left_hand"].astype(np.float32)
    rh_all = raw["right_hand"].astype(np.float32)
    offsets_in = raw["offsets"]
    clips_meta = meta["clips"]

    orig_list: list[np.ndarray] = []
    mir_list: list[np.ndarray] = []
    offsets_out = [0]

    for i in range(len(clips_meta)):
        s, e = int(offsets_in[i]), int(offsets_in[i + 1])
        p = pose_all[s:e]
        l = lh_all[s:e]
        r = rh_all[s:e]
        fo = extract_clip_features(p, l, r)
        pm, lm, rm = mirror_pose_and_hands(p, l, r)
        fm = extract_clip_features(pm, lm, rm)
        # Ensure matching length if rare NaN discrepancy
        if fo.shape[0] == 0:
            fo = np.zeros((1, STATIC_DIM), dtype=np.float32)
        if fm.shape[0] != fo.shape[0]:
            fm = fo.copy()
        orig_list.append(fo)
        mir_list.append(fm)
        offsets_out.append(offsets_out[-1] + fo.shape[0])
        if (i + 1) % 500 == 0 or i + 1 == len(clips_meta):
            print(f"  Extracted features for {i + 1}/{len(clips_meta)} clips", flush=True)

    np.savez_compressed(
        CACHE_FEATS,
        feats=np.concatenate(orig_list, axis=0),
        mir_feats=np.concatenate(mir_list, axis=0),
        offsets=np.asarray(offsets_out, dtype=np.int32),
    )
    return orig_list, mir_list, clips_meta


class IncludeHolisticDataset(Dataset):
    def __init__(
        self,
        clips_feat: list[np.ndarray],
        clips_mir: list[np.ndarray],
        labels: list[int],
        mean: np.ndarray,
        std: np.ndarray,
        window: int = 32,
        train: bool = True,
        bg_idx: int = 262,
        bg_ratio: float = 0.11,
        mirror_prob: float = 0.15,
    ):
        self.clips_feat = clips_feat
        self.clips_mir = clips_mir
        self.labels = labels
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.window = window
        self.train = train
        self.bg_idx = bg_idx
        self.bg_count = int(len(clips_feat) * bg_ratio) if train and bg_ratio > 0 else 0
        self.mirror_prob = mirror_prob

    def __len__(self) -> int:
        return len(self.clips_feat) + self.bg_count

    def _synthesize_bg(self) -> np.ndarray:
        kind = random.random()
        n = len(self.clips_feat)
        if kind < 0.65:
            # Cross-clip transition splice: tail of clip A + interpolation + head of clip B
            ia = random.randrange(n)
            ib = random.randrange(n)
            while self.labels[ib] == self.labels[ia]:
                ib = random.randrange(n)
            fa = self.clips_feat[ia]
            fb = self.clips_feat[ib]
            la = min(len(fa), random.randint(6, 14))
            lb = min(len(fb), random.randint(6, 14))
            tail_a = fa[-la:]
            head_b = fb[:lb]
            steps = random.randint(4, 7)
            alphas = np.linspace(0.15, 0.85, steps, dtype=np.float32)[:, None]
            bridge = (1.0 - alphas) * tail_a[-1:] + alphas * head_b[:1]
            # Keep presence flags binary during bridge
            bridge[:, 193:196] = (bridge[:, 193:196] >= 0.5).astype(np.float32)
            seq = np.concatenate([tail_a, bridge, head_b], axis=0)
        elif kind < 0.85:
            # Partial entry/exit ramp fragment (raising or lowering hands)
            ia = random.randrange(n)
            fa = self.clips_feat[ia]
            k = min(len(fa), random.randint(3, 6))
            frag = fa[:k] if random.random() < 0.5 else fa[-k:]
            seq = np.repeat(frag, max(2, 16 // max(1, k)), axis=0)[:18]
        else:
            # Static low-activity idle pose with micro-jitter
            ia = random.randrange(n)
            fa = self.clips_feat[ia]
            frame = fa[0 if random.random() < 0.5 else -1].copy()
            # Lower hands slightly below chest in torso space if pose present
            if frame[195] > 0.5:
                frame[183] = max(frame[183], 0.95)
                frame[187] = max(frame[187], 0.95)
            seq = np.repeat(frame[None, :], 24, axis=0)
            seq[:, :193] += np.random.normal(0.0, 0.008, size=(24, 193)).astype(np.float32)
        return seq

    def _augment_clip(self, seq: np.ndarray) -> np.ndarray:
        # With p=0.45 crop to raised-hand stroke (skipping resting-in-lap prelude/postlude)
        if len(seq) >= 16 and random.random() < 0.45 and np.any(seq[:, 195] > 0.5):
            raised = ((seq[:, 193] > 0.5) & (seq[:, 183] < 0.90)) | ((seq[:, 194] > 0.5) & (seq[:, 187] < 0.90))
            r_idx = np.where(raised)[0]
            if len(r_idx) >= 10:
                s = max(0, int(r_idx[0]) - random.randint(0, 3))
                e = min(len(seq), int(r_idx[-1]) + 1 + random.randint(0, 3))
                if e - s >= 10:
                    seq = seq[s:e]

        n = len(seq)
        # Temporal crop / boundary jitter (handles slightly trimmed or padded live streams)
        if n > 12 and random.random() < 0.75:
            start = random.randint(0, max(0, int(n * 0.14)))
            end = n - random.randint(0, max(0, int(n * 0.14)))
            if end - start >= 8:
                seq = seq[start:end]

        # Random speed warp via non-linear resampling
        if len(seq) >= 8 and random.random() < 0.65:
            target_len = random.randint(14, max(16, int(len(seq) * 1.35)))
            idx = np.linspace(0, len(seq) - 1, target_len).round().astype(np.int64)
            seq = seq[idx]

        seq = seq.copy()

        # Occasional pose dropout so cropped close-up hands still classify
        if random.random() < 0.12:
            seq[:, 166:190] = 0.0
            seq[:, 195] = 0.0

        # Occasional brief single-frame tracking glitch dropout
        if len(seq) > 10 and random.random() < 0.25:
            drop_t = random.randrange(len(seq))
            if random.random() < 0.5:
                seq[drop_t, 0:63] = 0.0
                seq[drop_t, 126:144] = 0.0
                seq[drop_t, 193] = 0.0
            else:
                seq[drop_t, 63:126] = 0.0
                seq[drop_t, 144:162] = 0.0
                seq[drop_t, 194] = 0.0

        # Gaussian coordinate jitter
        if random.random() < 0.8:
            noise = np.random.normal(0.0, 0.025, size=(len(seq), 193)).astype(np.float32)
            seq[:, :193] += noise
            # Keep absent hands strictly zero
            no_l = seq[:, 193] < 0.5
            no_r = seq[:, 194] < 0.5
            seq[no_l, 0:63] = 0.0
            seq[no_l, 126:144] = 0.0
            seq[no_r, 63:126] = 0.0
            seq[no_r, 144:162] = 0.0
        return seq

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if idx >= len(self.clips_feat):
            seq = self._synthesize_bg()
            y = self.bg_idx
        else:
            use_mirror = self.train and (random.random() < self.mirror_prob)
            seq = self.clips_mir[idx] if use_mirror else self.clips_feat[idx]
            y = self.labels[idx]
            if self.train:
                seq = self._augment_clip(seq)

        tensor = sequence_to_tensor(seq, window=self.window)
        x = np.clip((tensor - self.mean) / self.std, -10.0, 10.0).astype(np.float32)
        return torch.from_numpy(x), y


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    labels_list: list[str],
    bg_idx: int,
) -> dict:
    model.eval()
    correct1 = 0
    correct3 = 0
    correct5 = 0
    total = 0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            # Exclude background when measuring top-k closed-set sign classification on real clips
            word_logits = logits[:, :bg_idx]
            probs_full = F.softmax(logits, dim=-1)
            bg_wins = (probs_full.argmax(dim=-1) == bg_idx).cpu().numpy()
            top5 = torch.topk(word_logits, k=5, dim=-1).indices.cpu().numpy()
            y_np = y.numpy()
            for i in range(len(y_np)):
                yi = int(y_np[i])
                total += 1
                if top5[i, 0] == yi:
                    correct1 += 1
                if yi in top5[i, :3]:
                    correct3 += 1
                if yi in top5[i, :5]:
                    correct5 += 1
                all_preds.append((int(top5[i, 0]), bool(bg_wins[i])))
                all_targets.append(yi)

    bg_reject_rate = sum(1 for _, bg in all_preds if bg) / max(1, total)
    strict_top1 = sum(1 for (p, bg), t in zip(all_preds, all_targets) if not bg and p == t) / max(1, total)

    # Top confusions
    conf_counts: dict[tuple[str, str], int] = {}
    for (p, _), t in zip(all_preds, all_targets):
        if p != t:
            pair = (labels_list[t], labels_list[p])
            conf_counts[pair] = conf_counts.get(pair, 0) + 1
    top_conf = [
        {"actual": a, "predicted": b, "count": c}
        for (a, b), c in sorted(conf_counts.items(), key=lambda kv: -kv[1])[:12]
    ]
    return {
        "total": total,
        "top1": round(correct1 / max(1, total), 4),
        "strictTop1": round(strict_top1, 4),
        "top3": round(correct3 / max(1, total), 4),
        "top5": round(correct5 / max(1, total), 4),
        "bgFalseRejectRate": round(bg_reject_rate, 4),
        "topConfusions": top_conf,
    }


def eval_bg_rejection(
    model: nn.Module,
    val_ds: IncludeHolisticDataset,
    device: torch.device,
    bg_idx: int,
    n_samples: int = 300,
) -> float:
    model.eval()
    seqs = [sequence_to_tensor(val_ds._synthesize_bg(), window=val_ds.window) for _ in range(n_samples)]
    arr = np.clip((np.stack(seqs, axis=0) - val_ds.mean) / val_ds.std, -10.0, 10.0).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(arr).to(device))
        probs = F.softmax(logits, dim=-1)
        top1_probs, top1_idx = probs.max(dim=-1)
        rejected = ((top1_idx == bg_idx) | (top1_probs < 0.55)).float().mean().item()
    return round(float(rejected), 4)


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for pe, p in zip(ema_model.parameters(), model.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--hidden-dim", type=int, default=224)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(12, (torch.get_num_threads() or 8))))

    orig_list, mir_list, clips_meta = build_feature_cache()
    word_labels = sorted({c["label"] for c in clips_meta})
    all_labels = word_labels + [BG_LABEL]
    label_to_id = {lbl: idx for idx, lbl in enumerate(word_labels)}
    bg_idx = len(word_labels)

    display_map = {}
    category_map = {}
    for c in clips_meta:
        display_map[c["label"]] = c["display"]
        category_map[c["label"]] = c["category"]
    display_map[BG_LABEL] = "Transition"

    train_idx = [i for i, c in enumerate(clips_meta) if c["split"] == "train"]
    val_idx = [i for i, c in enumerate(clips_meta) if c["split"] == "val"]
    test_idx = [i for i, c in enumerate(clips_meta) if c["split"] == "test"]
    print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, classes={len(word_labels)}+bg")

    # Compute normalization mean/std strictly on training split
    train_tensors = [sequence_to_tensor(orig_list[i], window=args.window) for i in train_idx]
    stacked = np.concatenate(train_tensors, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(0.05, stacked.std(axis=0)).astype(np.float32)

    train_ds = IncludeHolisticDataset(
        [orig_list[i] for i in train_idx],
        [mir_list[i] for i in train_idx],
        [label_to_id[clips_meta[i]["label"]] for i in train_idx],
        mean, std, window=args.window, train=True, bg_idx=bg_idx, bg_ratio=0.11, mirror_prob=0.15,
    )
    val_ds = IncludeHolisticDataset(
        [orig_list[i] for i in val_idx],
        [mir_list[i] for i in val_idx],
        [label_to_id[clips_meta[i]["label"]] for i in val_idx],
        mean, std, window=args.window, train=False, bg_idx=bg_idx, bg_ratio=0.0, mirror_prob=0.0,
    )
    test_ds = IncludeHolisticDataset(
        [orig_list[i] for i in test_idx],
        [mir_list[i] for i in test_idx],
        [label_to_id[clips_meta[i]["label"]] for i in test_idx],
        mean, std, window=args.window, train=False, bg_idx=bg_idx, bg_ratio=0.0, mirror_prob=0.0,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignBridgeNet(
        in_dim=STATIC_DIM * 2,
        hidden_dim=args.hidden_dim,
        window=args.window,
        num_classes=len(all_labels),
        num_heads=4,
        dropout=0.18,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.025)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(5 * len(train_loader), total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, decay=0.992)
            loss_sum += float(loss.item())
            n_batches += 1

        val_metrics = evaluate_model(ema_model, val_loader, device, all_labels, bg_idx)
        score = val_metrics["strictTop1"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(ema_model.state_dict())
            best_epoch = epoch

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            elapsed = time.time() - t_start
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({elapsed:.0f}s) | "
                f"loss={loss_sum/n_batches:.3f} | "
                f"val strictTop1={val_metrics['strictTop1']*100:.2f}% "
                f"top1={val_metrics['top1']*100:.2f}% "
                f"top3={val_metrics['top3']*100:.2f}% "
                f"(best={best_score*100:.2f}% @ep{best_epoch})",
                flush=True,
            )

    ema_model.load_state_dict(best_state)
    val_final = evaluate_model(ema_model, val_loader, device, all_labels, bg_idx)
    test_final = evaluate_model(ema_model, test_loader, device, all_labels, bg_idx)
    bg_reject = eval_bg_rejection(ema_model, val_ds, device, bg_idx, n_samples=350)

    print("\n=== FINAL EVALUATION (BEST EMA CHECKPOINT) ===")
    print(f"Best epoch: {best_epoch}")
    print(f"Val  : strictTop1={val_final['strictTop1']*100:.2f}%  top1={val_final['top1']*100:.2f}%  top3={val_final['top3']*100:.2f}%  top5={val_final['top5']*100:.2f}%  bgFalseReject={val_final['bgFalseRejectRate']*100:.2f}%")
    print(f"Test : strictTop1={test_final['strictTop1']*100:.2f}%  top1={test_final['top1']*100:.2f}%  top3={test_final['top3']*100:.2f}%  top5={test_final['top5']*100:.2f}%  bgFalseReject={test_final['bgFalseRejectRate']*100:.2f}%")
    print(f"Transition/Idle Negative Rejection Rate: {bg_reject*100:.2f}%")
    print("Top test confusions:", test_final["topConfusions"][:8])

    metrics_summary = {
        "bestEpoch": best_epoch,
        "trainClips": len(train_idx),
        "valClips": len(val_idx),
        "testClips": len(test_idx),
        "numSigns": len(word_labels),
        "valStrictTop1": val_final["strictTop1"],
        "valTop1": val_final["top1"],
        "valTop3": val_final["top3"],
        "testStrictTop1": test_final["strictTop1"],
        "testTop1": test_final["top1"],
        "testTop3": test_final["top3"],
        "testTop5": test_final["top5"],
        "transitionRejectRate": bg_reject,
    }
    export_quantized_model(
        ema_model, mean, std, all_labels, display_map, category_map,
        metrics_summary, OUT_JSON, OUT_BIN,
    )
    print(f"Exported model: {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) + {OUT_BIN} ({OUT_BIN.stat().st_size/1024:.1f} KB)")

    # Save golden parity fixture from real held-out test clips
    fixture_samples = []
    ema_model.eval()
    for idx in test_idx[:12]:
        raw_seq = orig_list[idx]
        ten = sequence_to_tensor(raw_seq, window=args.window)
        x_in = np.clip((ten - mean) / std, -10.0, 10.0).astype(np.float32)
        with torch.no_grad():
            logits = ema_model(torch.from_numpy(x_in[None, ...]).to(device)).cpu().numpy()[0]
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
        pred_idx = int(probs.argmax())
        fixture_samples.append({
            "actual": clips_meta[idx]["label"],
            "predicted": all_labels[pred_idx],
            "topProb": round(float(probs[pred_idx]), 5),
            "probs": [round(float(p), 5) for p in probs],
            "frames": raw_seq.tolist(),
        })
    OUT_FIXTURE.write_text(json.dumps({"window": args.window, "samples": fixture_samples}), encoding="utf-8")
    print(f"Saved cross-language test fixture: {OUT_FIXTURE}")


if __name__ == "__main__":
    main()
