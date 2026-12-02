"""Extract raw MediaPipe hand + pose landmarks from the daskoushik/include videos.

Uses the exact .task files and detector options the browser uses (www/vendor, www/app.js), and saves
the raw per-frame detector output, one .npz per video, into dataset/landmarks/. Smoothing, hand-slot
assignment, 62 ms sampling and feature extraction happen later in replay.py, so they can change without
re-extracting.

Source is the local zip (default) or the Kaggle download URL (HTTP range reads, no full download).
Resumable: videos whose .npz already exists are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "dataset" / "raw" / "include.zip"
DEFAULT_OUT = ROOT / "dataset" / "landmarks"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/daskoushik/include"
HAND_TASK = ROOT / "www" / "vendor" / "hand_landmarker.task"
POSE_TASK = ROOT / "www" / "vendor" / "pose_landmarker_lite.task"
VIDEO_EXT = (".mov", ".mp4", ".avi")


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, so zipfile can read single members remotely."""

    def __init__(self, url: str):
        resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}))
        self.url = resp.url  # follow the redirect once; signed URL
        self.size = int(resp.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(source: str) -> zipfile.ZipFile:
    if source.startswith("http://") or source.startswith("https://"):
        return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(source), 1 << 20))
    return zipfile.ZipFile(source)


def parse_member(name: str) -> dict | None:
    """'Adjectives_1of8/Adjectives/1. loud/MVI_5177.MOV' -> label 'loud', category 'Adjectives'."""
    if not name.lower().endswith(VIDEO_EXT):
        return None
    parts = name.split("/")[:-1]
    if parts and parts[-1].strip().lower() == "extra":  # e.g. '5. Beautiful/Extra/MVI_x.MOV' belongs to Beautiful
        parts = parts[:-1]
    if len(parts) < 2:
        return None
    word_dir = parts[-1]
    display = re.sub(r"^\s*\d+\s*\.\s*", "", word_dir).strip()
    label = re.sub(r"[^a-z0-9]+", "_", display.lower()).strip("_")
    if not label:
        return None
    display = display[:1].upper() + display[1:]
    category = parts[-2].replace("_", " ")
    return {"member": name, "label": label, "display": display, "category": category}


def out_name(member: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(member).stem)
    return f"{hashlib.sha1(member.encode()).hexdigest()[:12]}_{stem}.npz"


_worker: dict = {}


def _init_worker(source: str, max_side: int) -> None:
    import mediapipe as mp  # noqa: F401  (import in worker process only)
    from mediapipe.tasks.python import BaseOptions, vision

    _worker["zip"] = open_zip(source)
    _worker["max_side"] = max_side
    _worker["vision"] = vision
    _worker["BaseOptions"] = BaseOptions
    _worker["tmp"] = Path(tempfile.mkdtemp(prefix="signly_extract_"))


def _new_landmarkers():
    vision, BaseOptions = _worker["vision"], _worker["BaseOptions"]
    mode = vision.RunningMode.VIDEO
    # Options mirror www/app.js handCommon / poseCommon.
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_TASK)), running_mode=mode, num_hands=2,
        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45, min_tracking_confidence=0.4))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_TASK)), running_mode=mode, num_poses=1,
        min_pose_detection_confidence=0.45, min_pose_presence_confidence=0.45, min_tracking_confidence=0.45))
    return hand, pose


def extract_video(path: str, max_side: int) -> dict:
    """Run hand + pose landmarkers on every frame of one video file. Returns arrays for np.savez."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    hand, pose = _new_landmarkers()
    t_ms, hands, hand_label, hand_score, poses = [], [], [], [], []
    width = height = 0
    last_ts = -1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = int(round(pos)) if pos and pos > 0 else int(round(idx * 1000.0 / fps))
            ts = max(ts, last_ts + 1)
            last_ts = ts
            idx += 1
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hr = hand.detect_for_video(image, ts)
            pr = pose.detect_for_video(image, ts)

            fh = np.full((2, 21, 3), np.nan, dtype=np.float32)
            fl = np.full(2, -1, dtype=np.int8)  # 0 = MediaPipe "Right", 1 = "Left", -1 = none
            fs = np.zeros(2, dtype=np.float32)
            for i, lm in enumerate(hr.hand_landmarks[:2]):
                fh[i] = [[p.x, p.y, p.z] for p in lm]
                cat = hr.handedness[i][0] if i < len(hr.handedness) and hr.handedness[i] else None
                if cat is not None:
                    name = (cat.category_name or cat.display_name or "").lower()
                    fl[i] = 0 if "right" in name else (1 if "left" in name else -1)
                    fs[i] = cat.score
            fp = np.full((33, 4), np.nan, dtype=np.float32)
            if pr.pose_landmarks:
                fp[:] = [[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0] for p in pr.pose_landmarks[0]]
            t_ms.append(ts)
            hands.append(fh)
            hand_label.append(fl)
            hand_score.append(fs)
            poses.append(fp)
    finally:
        cap.release()
        hand.close()
        pose.close()
    if not t_ms:
        raise RuntimeError("no frames decoded")
    return {
        "t_ms": np.asarray(t_ms, dtype=np.int32),
        "hands": np.stack(hands),
        "hand_label": np.stack(hand_label),
        "hand_score": np.stack(hand_score),
        "pose": np.stack(poses),
        "size": np.asarray([width, height], dtype=np.int32),
    }


def _process(info: dict, out_dir: str) -> tuple[str, str | None, int]:
    dest = Path(out_dir) / out_name(info["member"])
    if dest.exists():
        return info["member"], None, -1
    zf: zipfile.ZipFile = _worker["zip"]
    suffix = Path(info["member"]).suffix.lower()
    tmp_video = _worker["tmp"] / f"clip{suffix}"
    try:
        with zf.open(info["member"]) as src, open(tmp_video, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        arrays = extract_video(str(tmp_video), _worker["max_side"])
        tmp_out = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_out, meta=np.asarray(json.dumps(info)), **arrays)
        os.replace(tmp_out, dest)
        return info["member"], None, int(arrays["t_ms"].shape[0])
    except Exception as exc:  # keep going; failures are listed and retried on the next run
        return info["member"], f"{type(exc).__name__}: {exc}", 0
    finally:
        tmp_video.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SOURCE), help="local zip path, or 'kaggle' / URL to stream")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-side", type=int, default=640, help="detector input long side (browser high tier)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke test)")
    args = ap.parse_args()

    source = KAGGLE_URL if args.source == "kaggle" else args.source
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open_zip(source) as zf:
        infos = [i for i in (parse_member(n) for n in zf.namelist()) if i]
    if args.limit:
        infos = infos[: args.limit]
    todo = [i for i in infos if not (out / out_name(i["member"])).exists()]
    print(f"{len(infos)} videos, {len(infos) - len(todo)} already extracted, {len(todo)} to go, "
          f"{args.workers} workers", flush=True)

    failures: list[str] = []
    started = time.time()
    done = 0
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(source, args.max_side)) as pool:
        futures = [pool.submit(_process, i, str(out)) for i in todo]
        for fut in as_completed(futures):
            member, err, _frames = fut.result()
            done += 1
            if err:
                failures.append(f"{member}\t{err}")
            if done % 50 == 0 or done == len(todo):
                rate = done / max(1e-6, time.time() - started)
                eta = (len(todo) - done) / max(rate, 1e-6) / 60
                print(f"  {done}/{len(todo)} ({rate:.2f}/s, ETA {eta:.0f} min, {len(failures)} failed)", flush=True)

    (out / "failures.txt").write_text("\n".join(failures), encoding="utf-8")
    index = []
    for info in infos:
        if (out / out_name(info["member"])).exists():
            index.append({**info, "file": out_name(info["member"])})
    (out / "index.json").write_text(json.dumps({"clips": index}, indent=0), encoding="utf-8")
    print(f"Done: {len(index)}/{len(infos)} extracted, {len(failures)} failed (see failures.txt)")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
