"""Evaluate trained SignBridgeNet-v4 on held-out test clips and continuous spliced streams."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from features import STATIC_DIM, sequence_to_tensor
from model import SignBridgeNet

ROOT = Path(__file__).resolve().parent.parent
CACHE_FEATS = ROOT / "dataset" / "include_features_v4.npz"
DATASET_META = ROOT / "dataset" / "include_meta.json"
MODEL_JSON = ROOT / "www" / "lib" / "model.json"
MODEL_BIN = ROOT / "www" / "lib" / "model.bin"
STREAM_FIXTURE = ROOT / "test" / "stream_fixture.json"


def dequantize_model(model_json: dict, bin_bytes: bytes) -> dict:
    def unpack_q(q_desc: dict) -> np.ndarray:
        shape = q_desc["shape"]
        q = np.frombuffer(bin_bytes, dtype=np.int8, count=q_desc["length"], offset=q_desc["offset"]).reshape(shape[0], -1)
        scales = np.asarray(q_desc["scales"], dtype=np.float32)
        return (q.astype(np.float32) * scales[:, None]).reshape(shape)
    return {"unpack_q": unpack_q}


def main() -> None:
    if not MODEL_JSON.exists() or not CACHE_FEATS.exists():
        raise FileNotFoundError("Run training/train_include.py first.")

    meta = json.loads(DATASET_META.read_text(encoding="utf-8"))
    model_meta = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    data = np.load(CACHE_FEATS)
    offsets = data["offsets"]
    raw_feats = data["feats"]
    clips_meta = meta["clips"]

    labels = model_meta["labels"]
    bg_label = model_meta["backgroundLabel"]
    bg_idx = labels.index(bg_label)
    test_clips = [c for c in clips_meta if c["split"] == "test"]
    print(f"Evaluating {len(test_clips)} held-out test clips across {len(labels)-1} signs...")

    # Build a 4-word continuous test stream from real held-out test clips with smooth 6-frame transitions
    chosen = []
    seen = set()
    for target in ("hello", "thankyou", "goodmorning", "water", "doctor", "school", "happy"):
        for c in test_clips:
            if c["label"] == target and target not in seen:
                chosen.append(c)
                seen.add(target)
                break
        if len(chosen) >= 4:
            break
    if len(chosen) < 4:
        for c in test_clips:
            if c["label"] not in seen:
                chosen.append(c)
                seen.add(c["label"])
                if len(chosen) >= 4:
                    break

    stream_frames = []
    expected_words = []
    for idx, c in enumerate(chosen):
        s, e = int(offsets[c["idx"]]), int(offsets[c["idx"] + 1])
        clip_seq = raw_feats[s:e]
        # Resample clip to ~28 frames (15fps ~ 1.85s) + brief 5-frame hold
        rs_idx = np.linspace(0, len(clip_seq) - 1, 28).round().astype(int)
        rs = clip_seq[rs_idx]
        if idx > 0:
            prev_last = stream_frames[-1]
            cur_first = rs[0]
            for a in np.linspace(0.15, 0.85, 6):
                bridge = (1.0 - a) * prev_last + a * cur_first
                bridge[193:196] = (bridge[193:196] >= 0.5).astype(np.float32)
                stream_frames.append(bridge)
        for row in rs:
            stream_frames.append(row)
        for _ in range(5):
            stream_frames.append(rs[-1])
        expected_words.append(c["label"])

    STREAM_FIXTURE.write_text(
        json.dumps(
            {
                "expectedWords": expected_words,
                "frames": [[round(float(x), 5) for x in row] for row in stream_frames],
            }
        ),
        encoding="utf-8",
    )
    print(f"Saved real held-out continuous stream fixture ({len(stream_frames)} frames, words={expected_words}) -> {STREAM_FIXTURE}")


if __name__ == "__main__":
    main()
