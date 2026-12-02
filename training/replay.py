"""Replay raw MediaPipe output through the browser's live landmark pipeline.

Line-for-line mirror of createLandmarkPipeline() in www/lib/core.js plus the pose scheduling in
www/app.js processVideoFrame. test/replay_fixture.json (make_parity_fixture.py) keeps both equal.
"""

from __future__ import annotations

import math

import numpy as np

from features import extract_frame_features

POSE_EMA_PREV = 0.25
HAND_EMA_PREV = 0.16
SAMPLE_MS = 62
# Pose index pairs swapped when mirroring (MediaPipe BlazePose 33-point topology).
POSE_MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23,
               26, 25, 28, 27, 30, 29, 32, 31]


def _ema(prev: np.ndarray, raw: np.ndarray, a: float) -> np.ndarray:
    return prev * a + raw * (1.0 - a)


class LandmarkPipeline:
    def __init__(self, sample_ms: int = SAMPLE_MS):
        self.sample_ms = sample_ms
        self.pose: np.ndarray | None = None  # (33, 3) float64
        self.hands: list[np.ndarray | None] = [None, None]  # (21, 3) float64 each
        self.last_sample_at = -math.inf

    def update_pose(self, raw_pose: np.ndarray | None, has_hands: bool) -> None:
        if raw_pose is not None:
            raw = raw_pose[:, :3].astype(np.float64)
            self.pose = _ema(self.pose, raw, POSE_EMA_PREV) if self.pose is not None else raw.copy()
        elif not has_hands:
            self.pose = None

    def _assign(self, raw_hands: list[np.ndarray], labels: list[int], aspect: float) -> list[np.ndarray | None]:
        nxt: list[np.ndarray | None] = [None, None]
        if not raw_hands:
            return nxt

        def smooth(slot: int, raw: np.ndarray) -> None:
            prev = self.hands[slot]
            nxt[slot] = _ema(prev, raw, HAND_EMA_PREV) if prev is not None else raw.copy()

        pose = self.pose
        has_wrists = pose is not None and pose.shape[0] >= 17 and np.isfinite(pose[15, 0]) and np.isfinite(pose[16, 0])
        if has_wrists:
            def d2(h: np.ndarray, pi: int) -> float:
                return math.hypot((h[0, 0] - pose[pi, 0]) * aspect, h[0, 1] - pose[pi, 1])

            if len(raw_hands) == 1:
                d_l, d_r = d2(raw_hands[0], 15), d2(raw_hands[0], 16)
                if min(d_l, d_r) < 0.38:
                    smooth(0 if d_l <= d_r else 1, raw_hands[0])
                    return nxt
            else:
                h0, h1 = raw_hands[0], raw_hands[1]
                cost01 = d2(h0, 15) + d2(h1, 16)
                cost10 = d2(h0, 16) + d2(h1, 15)
                if min(cost01, cost10) < 0.75:
                    if cost01 <= cost10:
                        smooth(0, h0)
                        smooth(1, h1)
                    else:
                        smooth(0, h1)
                        smooth(1, h0)
                    return nxt
        for i, raw in enumerate(raw_hands[:2]):
            lab = labels[i] if i < len(labels) else -1
            slot = 0 if lab == 0 else (1 if lab == 1 else (1 if i == 0 else 0))
            if nxt[slot] is not None:
                slot = 1 if slot == 0 else 0
            smooth(slot, raw)
        return nxt

    def step(self, raw_hands: list[np.ndarray], labels: list[int], raw_pose: np.ndarray | None,
             aspect: float, now_ms: float) -> np.ndarray | None:
        """Returns the feature vector if this frame was pushed into the model window, else None."""
        self.update_pose(raw_pose, len(raw_hands) > 0)
        self.hands = self._assign(raw_hands, labels, aspect)
        feat = extract_frame_features(self.hands[0], self.hands[1], self.pose, aspect=aspect)
        if feat is not None and now_ms - self.last_sample_at >= self.sample_ms:
            self.last_sample_at = now_ms
            return feat
        return None


def mirror_raw(clip: dict) -> dict:
    """Horizontally flip raw detector output, as if the video were mirrored."""
    hands = clip["hands"].copy()
    hands[..., 0] = 1.0 - hands[..., 0]
    labels = clip["hand_label"].copy()
    labels = np.where(labels == 0, 1, np.where(labels == 1, 0, labels)).astype(np.int8)
    pose = clip["pose"][:, POSE_MIRROR, :].copy()
    pose[..., 0] = 1.0 - pose[..., 0]
    return {**clip, "hands": hands, "hand_label": labels, "pose": pose}


def replay_clip(clip, pose_every: int = 2, drop_pose: bool = False, mirror: bool = False,
                trace: list | None = None) -> np.ndarray:
    """Features the browser would push for this clip: (T, 196) float32.

    pose_every mirrors app.js: pose runs only on frames with hands, when poseTick % pose_every == 1 or no
    smoothed pose exists yet (poseTick counts every detection frame). trace, if given, collects the exact
    per-frame pipeline inputs and outputs (used for the JS parity fixture).
    """
    clip = {k: clip[k] for k in ("t_ms", "hands", "hand_label", "pose", "size")}
    if mirror:
        clip = mirror_raw(clip)
    width, height = int(clip["size"][0]), int(clip["size"][1])
    aspect = width / height
    pipe = LandmarkPipeline()
    out = []
    pose_tick = 0
    for t in range(len(clip["t_ms"])):
        raw_hands, labels = [], []
        for i in range(2):
            h = clip["hands"][t, i]
            if np.isfinite(h[0, 0]):
                raw_hands.append(h.astype(np.float64))
                labels.append(int(clip["hand_label"][t, i]))
        pose_tick += 1
        hands_found = len(raw_hands) > 0
        want_pose = (not drop_pose) and hands_found and (pose_tick % pose_every == 1 or pipe.pose is None)
        raw_pose = None
        if want_pose and np.isfinite(clip["pose"][t, 0, 0]):
            raw_pose = clip["pose"][t]
        feat = pipe.step(raw_hands, labels, raw_pose, aspect, float(clip["t_ms"][t]))
        if trace is not None:
            trace.append((raw_hands, labels, raw_pose, aspect, float(clip["t_ms"][t]), feat))
        if feat is not None:
            out.append(feat)
    if not out:
        return np.zeros((0, 196), dtype=np.float32)
    return np.stack(out).astype(np.float32)
