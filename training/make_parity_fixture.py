"""Write test/replay_fixture.json: real clips' pipeline inputs + the features Python pushes.

test/core.test.mjs replays the same inputs through createLandmarkPipeline() and requires equal features.
Picks clips with hand dropouts and two-hand frames so slot assignment and EMA resets are exercised.
"""

import json
import sys
from pathlib import Path

import numpy as np

from replay import replay_clip

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test" / "replay_fixture.json"


def to_pts(arr: np.ndarray) -> list[dict]:
    return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in arr]


def build_case(npz_path: Path, pose_every: int) -> dict:
    clip = dict(np.load(npz_path))
    trace: list = []
    replay_clip(clip, pose_every=pose_every, trace=trace)
    frames = []
    for raw_hands, labels, raw_pose, aspect, t, feat in trace:
        frames.append({
            "t": t,
            "aspect": aspect,
            "hands": [to_pts(h) for h in raw_hands],
            "handedness": [[{"categoryName": "Right" if lab == 0 else ("Left" if lab == 1 else "")}] for lab in labels],
            "pose": [to_pts(raw_pose)] if raw_pose is not None else None,
            "feature": [round(float(v), 6) for v in feat] if feat is not None else None,
        })
    return {"file": npz_path.name, "poseEvery": pose_every, "frames": frames}


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset" / "landmarks"
    files = sorted(src.glob("*.npz"))
    scored = []
    for f in files[:400]:
        d = np.load(f)
        present = np.isfinite(d["hands"][:, :, 0, 0])
        both = float(present.all(axis=1).mean())
        flips = int(np.abs(np.diff(present.sum(axis=1))).sum())
        scored.append((both, flips, f))
    two_hand = max(scored, key=lambda s: s[0])[2]
    flicker = max(scored, key=lambda s: s[1])[2]
    one_hand = min(scored, key=lambda s: s[0])[2]
    cases = [build_case(two_hand, 2), build_case(flicker, 5), build_case(one_hand, 8)]
    OUT.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB): " + ", ".join(c["file"] for c in cases))


if __name__ == "__main__":
    main()
