"""Canonical holistic feature extraction shared identically with www/lib/core.js."""

import math
import numpy as np

STATIC_DIM = 196
DEFAULT_ASPECT = 1.0

FINGER_TRIPLETS = (
    (1, 2, 4),
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)
TIP_INDICES = (4, 8, 12, 16, 20)
NON_THUMB_TIPS = (8, 12, 16, 20)
ADJ_TIPS = ((4, 8), (8, 12), (12, 16), (16, 20))


def _valid_pt3(pt: np.ndarray) -> bool:
    return bool(np.isfinite(pt[0]) and np.isfinite(pt[1]) and np.isfinite(pt[2]))


def _valid_pt2(pt: np.ndarray) -> bool:
    return bool(np.isfinite(pt[0]) and np.isfinite(pt[1]))


def _clamp(v: float, lo: float = -6.0, hi: float = 6.0) -> float:
    return hi if v > hi else (lo if v < lo else v)


def _hand_features(hand: np.ndarray | None, aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Return (shape63, geom18, palm_dir2, scale, valid) for one 21x3 hand array."""
    shape = np.zeros(63, dtype=np.float32)
    geom = np.zeros(18, dtype=np.float32)
    palm_dir = np.zeros(2, dtype=np.float32)

    if hand is None or hand.shape != (21, 3):
        return shape, geom, palm_dir, 0.0, False
    if not np.all(np.isfinite(hand[:, :2])):
        return shape, geom, palm_dir, 0.0, False

    z_col = np.where(np.isfinite(hand[:, 2]), hand[:, 2], 0.0)
    iso = np.stack([hand[:, 0] * aspect, hand[:, 1], z_col * aspect], axis=-1).astype(np.float64)

    wrist = iso[0]
    mid_mcp = iso[9]
    scale = max(0.01, float(np.linalg.norm(mid_mcp - wrist)))

    normed = (iso - wrist) / scale
    shape[:] = np.clip(normed.reshape(63), -6.0, 6.0).astype(np.float32)

    # 5 fingertip-to-wrist distances
    g_idx = 0
    for idx in TIP_INDICES:
        geom[g_idx] = _clamp(float(np.linalg.norm(normed[idx])), 0.0, 6.0)
        g_idx += 1

    # 4 fingertip-to-thumb distances
    thumb = normed[4]
    for idx in NON_THUMB_TIPS:
        geom[g_idx] = _clamp(float(np.linalg.norm(normed[idx] - thumb)), 0.0, 6.0)
        g_idx += 1

    # 4 adjacent fingertip spreads
    for a, b in ADJ_TIPS:
        geom[g_idx] = _clamp(float(np.linalg.norm(normed[a] - normed[b])), 0.0, 6.0)
        g_idx += 1

    # 5 finger curl cosines
    for a, b, c in FINGER_TRIPLETS:
        v1 = normed[b] - normed[a]
        v2 = normed[c] - normed[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            geom[g_idx] = _clamp(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
        g_idx += 1

    # 2D palm direction in isotropic image plane
    dx = float(iso[9, 0] - iso[0, 0])
    dy = float(iso[9, 1] - iso[0, 1])
    dn = math.hypot(dx, dy)
    if dn > 1e-6:
        palm_dir[0] = dx / dn
        palm_dir[1] = dy / dn

    return shape, geom, palm_dir, scale, True


def extract_frame_features(
    left_hand: np.ndarray | None,
    right_hand: np.ndarray | None,
    pose: np.ndarray | None,
    aspect: float = DEFAULT_ASPECT,
) -> np.ndarray | None:
    """Extract 196-dim canonical holistic feature vector for one frame."""
    l_shape, l_geom, l_palm, l_scale, has_l = _hand_features(left_hand, aspect)
    r_shape, r_geom, r_palm, r_scale, has_r = _hand_features(right_hand, aspect)
    if not has_l and not has_r:
        return None

    out = np.zeros(STATIC_DIM, dtype=np.float32)
    out[0:63] = l_shape
    out[63:126] = r_shape
    out[126:144] = l_geom
    out[144:162] = r_geom
    out[162:164] = l_palm
    out[164:166] = r_palm

    has_pose = False
    pose_iso = None
    if pose is not None and pose.shape[0] >= 17 and _valid_pt2(pose[11]) and _valid_pt2(pose[12]):
        pose_iso = np.stack([pose[:, 0] * aspect, pose[:, 1]], axis=-1).astype(np.float64)
        l_sh = pose_iso[11]
        r_sh = pose_iso[12]
        body_scale = float(np.linalg.norm(l_sh - r_sh))
        if body_scale >= 0.05:
            has_pose = True
            center = 0.5 * (l_sh + r_sh)

            # Nose
            nose = pose_iso[0] if _valid_pt2(pose[0]) else (center + np.array([0.0, -0.75 * body_scale]))
            # Mouth midpoint
            if _valid_pt2(pose[9]) and _valid_pt2(pose[10]):
                mouth = 0.5 * (pose_iso[9] + pose_iso[10])
            else:
                mouth = nose + np.array([0.0, 0.14 * body_scale])

            joints = [
                nose,
                mouth,
                l_sh,
                r_sh,
                pose_iso[13] if _valid_pt2(pose[13]) else l_sh,
                pose_iso[14] if _valid_pt2(pose[14]) else r_sh,
                pose_iso[15] if _valid_pt2(pose[15]) else (pose_iso[13] if _valid_pt2(pose[13]) else l_sh),
                pose_iso[16] if _valid_pt2(pose[16]) else (pose_iso[14] if _valid_pt2(pose[14]) else r_sh),
            ]
            p_idx = 166
            for pt in joints:
                out[p_idx] = _clamp((pt[0] - center[0]) / body_scale, -4.0, 4.0)
                out[p_idx + 1] = _clamp((pt[1] - center[1]) / body_scale, -4.0, 4.0)
                p_idx += 2

            lw = np.array([left_hand[0, 0] * aspect, left_hand[0, 1]], dtype=np.float64) if has_l else (
                pose_iso[15] if _valid_pt2(pose[15]) else None
            )
            rw = np.array([right_hand[0, 0] * aspect, right_hand[0, 1]], dtype=np.float64) if has_r else (
                pose_iso[16] if _valid_pt2(pose[16]) else None
            )
            if lw is not None:
                out[182] = _clamp((lw[0] - center[0]) / body_scale, -4.0, 4.0)
                out[183] = _clamp((lw[1] - center[1]) / body_scale, -4.0, 4.0)
                out[184] = _clamp((lw[0] - nose[0]) / body_scale, -4.0, 4.0)
                out[185] = _clamp((lw[1] - nose[1]) / body_scale, -4.0, 4.0)
            if rw is not None:
                out[186] = _clamp((rw[0] - center[0]) / body_scale, -4.0, 4.0)
                out[187] = _clamp((rw[1] - center[1]) / body_scale, -4.0, 4.0)
                out[188] = _clamp((rw[0] - nose[0]) / body_scale, -4.0, 4.0)
                out[189] = _clamp((rw[1] - nose[1]) / body_scale, -4.0, 4.0)
            if lw is not None and rw is not None:
                dx = (lw[0] - rw[0]) / body_scale
                dy = (lw[1] - rw[1]) / body_scale
                out[190] = _clamp(dx, -4.0, 4.0)
                out[191] = _clamp(dy, -4.0, 4.0)
                out[192] = _clamp(math.hypot(dx, dy), 0.0, 5.0)

    if not has_pose and has_l and has_r:
        lw = np.array([left_hand[0, 0] * aspect, left_hand[0, 1]], dtype=np.float64)
        rw = np.array([right_hand[0, 0] * aspect, right_hand[0, 1]], dtype=np.float64)
        ref = max(0.08, 2.0 * (l_scale + r_scale))
        dx = (lw[0] - rw[0]) / ref
        dy = (lw[1] - rw[1]) / ref
        out[190] = _clamp(dx, -4.0, 4.0)
        out[191] = _clamp(dy, -4.0, 4.0)
        out[192] = _clamp(math.hypot(dx, dy), 0.0, 5.0)

    out[193] = 1.0 if has_l else 0.0
    out[194] = 1.0 if has_r else 0.0
    out[195] = 1.0 if has_pose else 0.0
    return out


def sequence_to_tensor(frames: np.ndarray, window: int = 36) -> np.ndarray:
    """Resample/pad (T, 196) clip or window into (window, 392) [static, delta] array."""
    n = frames.shape[0]
    if n == 0:
        return np.zeros((window, STATIC_DIM * 2), dtype=np.float32)
    if n > window:
        idx = np.linspace(0, n - 1, window).round().astype(np.int64)
        seq = frames[idx]
    elif n < window:
        pad = np.repeat(frames[:1], window - n, axis=0)
        seq = np.concatenate([pad, frames], axis=0)
    else:
        seq = frames
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    # Zero velocity spikes when a hand or pose newly appears/disappears
    for flag_idx, slice_start, slice_end in ((193, 0, 63), (194, 63, 126), (195, 166, 193)):
        changed = np.abs(vel[:, flag_idx]) > 0.5
        if np.any(changed):
            vel[changed, slice_start:slice_end] = 0.0
            if flag_idx == 193:
                vel[changed, 126:144] = 0.0
                vel[changed, 162:164] = 0.0
                vel[changed, 182:186] = 0.0
                vel[changed, 190:193] = 0.0
            elif flag_idx == 194:
                vel[changed, 144:162] = 0.0
                vel[changed, 164:166] = 0.0
                vel[changed, 186:190] = 0.0
                vel[changed, 190:193] = 0.0
    return np.concatenate([seq, vel], axis=-1).astype(np.float32)
