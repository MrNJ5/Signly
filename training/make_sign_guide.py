"""Generate the sign guide: www/lib/signs.json (index: metadata and instructions) and
www/lib/signs/<word>.json (each sign's keyframes, fetched only when that sign is opened)."""

import json
from pathlib import Path

import numpy as np

from features import DEFAULT_ASPECT
from replay import LandmarkPipeline
from train_include import load_clips

ROOT = Path(__file__).resolve().parent.parent
LANDMARKS = ROOT / "dataset" / "landmarks"
OUT_GUIDE = ROOT / "www" / "lib" / "signs.json"
OUT_FRAMES = ROOT / "www" / "lib" / "signs"
MODEL_JSON = ROOT / "www" / "lib" / "model.json"

N_KEYFRAMES = 32
# nose, mouth L/R, shoulders, elbows, wrists, then eyes (appended so indices 3/4 = shoulders, 7/8 = wrists)
POSE_INDICES = (0, 9, 10, 11, 12, 13, 14, 15, 16, 2, 5)
# Canvas box (0-1000): shoulder centre sits here and shoulders span SHOULDER_UNITS, leaving room for
# the head above and the torso to the waist below.
SHOULDER_CENTER = (500.0, 410.0)
SHOULDER_UNITS = 330.0


def interpolate_nan_2d(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    t_len, n_pts, _ = out.shape
    xs = np.arange(t_len)
    for j in range(n_pts):
        for c in range(2):
            col = out[:, j, c]
            valid = np.isfinite(col)
            if np.any(valid):
                out[:, j, c] = np.interp(xs, xs[valid], col[valid])
    return out


def fill_short_hand_gaps(arr: np.ndarray, max_gap: int = 12) -> np.ndarray:
    out = arr.copy()
    valid = np.where(np.isfinite(out[:, 0, 0]))[0]
    if len(valid) < 2:
        return out
    for idx in range(len(valid) - 1):
        a, b = int(valid[idx]), int(valid[idx + 1])
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                alpha = k / (gap + 1)
                out[a + k] = (1.0 - alpha) * out[a] + alpha * out[b]
    return out


def article_for(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def describe_handshape(hand_xy: np.ndarray) -> str:
    if not np.all(np.isfinite(hand_xy)):
        return "relaxed hand"
    wrist = hand_xy[0]
    palm = max(1e-4, float(np.linalg.norm(hand_xy[9] - wrist)))
    d_thumb = float(np.linalg.norm(hand_xy[4] - wrist)) / palm
    d_index = float(np.linalg.norm(hand_xy[8] - wrist)) / palm
    d_middle = float(np.linalg.norm(hand_xy[12] - wrist)) / palm
    d_ring = float(np.linalg.norm(hand_xy[16] - wrist)) / palm
    d_pinky = float(np.linalg.norm(hand_xy[20] - wrist)) / palm

    ext_count = sum(d > 1.35 for d in (d_index, d_middle, d_ring, d_pinky))
    pinch_idx = float(np.linalg.norm(hand_xy[8] - hand_xy[4])) / palm

    if pinch_idx < 0.45 and d_middle > 1.25 and d_ring > 1.25:
        return "thumb and index pinched together, other fingers open"
    if pinch_idx < 0.45 and ext_count <= 1:
        return "thumb and index pinched in a small circle"
    if d_index > 1.4 and d_middle < 1.15 and d_ring < 1.15 and d_pinky < 1.15:
        return "index finger extended, remaining fingers curled"
    if d_index > 1.4 and d_middle > 1.4 and d_ring < 1.2 and d_pinky < 1.2:
        return "index and middle fingers extended in a V/two shape"
    if d_thumb > 1.15 and d_index < 1.15 and d_middle < 1.15 and d_ring < 1.15 and d_pinky < 1.15:
        return "closed fist with thumb extended"
    if ext_count == 0:
        return "closed fist / curled fingers"
    if ext_count >= 3:
        return "open palm with fingers extended"
    return "partially curved hand"


def analyze_zone(wrist_xy: np.ndarray, nose_xy: np.ndarray, center_xy: np.ndarray, body_scale: float) -> str:
    dy_nose = (wrist_xy[1] - nose_xy[1]) / body_scale
    dx_nose = abs(wrist_xy[0] - nose_xy[0]) / body_scale
    dy_center = (wrist_xy[1] - center_xy[1]) / body_scale
    if dy_nose < 0.15:
        return "near forehead / temple level"
    if dy_nose < 0.55 and dx_nose < 0.85:
        return "near face / chin level"
    if dy_center < 0.25:
        return "at shoulder / upper-chest height"
    if dy_center < 0.85:
        return "in front of your chest"
    return "in front of your torso"


def analyze_motion(traj_xy: np.ndarray, body_scale: float) -> str:
    if len(traj_xy) < 3:
        return "hold steadily in position"
    diffs = np.diff(traj_xy, axis=0) / body_scale
    step_dists = np.linalg.norm(diffs, axis=-1)
    path_len = float(np.sum(step_dists))
    net = (traj_xy[-1] - traj_xy[0]) / body_scale
    net_dist = float(np.linalg.norm(net))

    dom_axis = 0 if np.ptp(traj_xy[:, 0]) > np.ptp(traj_xy[:, 1]) else 1
    vel_axis = diffs[:, dom_axis]
    significant = vel_axis[np.abs(vel_axis) > 0.025]
    reversals = int(np.sum(significant[1:] * significant[:-1] < 0)) if len(significant) >= 2 else 0

    if path_len < 0.30 and net_dist < 0.20:
        return "hold the handshape steady in place"
    if reversals >= 2 and net_dist < path_len * 0.45:
        return "repeat a smooth tapping or oscillating motion"
    if path_len > net_dist * 2.1 and net_dist < 0.45:
        return "trace a smooth circular or arc motion"

    dx, dy = float(net[0]), float(net[1])
    parts = []
    if abs(dy) > 0.18:
        parts.append("upward" if dy < 0 else "downward")
    if abs(dx) > 0.18:
        parts.append("outward to the side" if abs(dx) > abs(dy) * 0.7 else "across")
    if not parts:
        return "move smoothly through a short controlled arc"
    return f"move smoothly {' and '.join(parts)}"


def clip_score(pose: np.ndarray, lh: np.ndarray, rh: np.ndarray) -> float:
    pose_vis = float(np.mean(np.isfinite(pose[:, [0, 11, 12, 15, 16], 0])))
    lh_vis = float(np.mean(np.isfinite(lh[:, 0, 0])))
    rh_vis = float(np.mean(np.isfinite(rh[:, 0, 0])))
    any_hand = float(np.mean(np.isfinite(lh[:, 0, 0]) | np.isfinite(rh[:, 0, 0])))
    len_penalty = abs(len(pose) - 62) / 120.0
    return pose_vis * 2.0 + any_hand * 2.5 + 0.3 * (lh_vis + rh_vis) - len_penalty


def active_stroke_slice(pose_sub: np.ndarray, l_raw: np.ndarray, r_raw: np.ndarray) -> tuple[int, int]:
    """Trim leading/trailing lap-rest prelude/postlude while keeping the sign preparation and stroke."""
    valid_hand = np.where(np.isfinite(l_raw[:, 0, 0]) | np.isfinite(r_raw[:, 0, 0]))[0]
    if len(valid_hand) == 0:
        return 0, len(l_raw)
    s0, e0 = int(valid_hand[0]), int(valid_hand[-1]) + 1

    # Estimate torso shoulder line and rest y using pose wrists/hands
    sh_y = np.nanmedian(0.5 * (pose_sub[:, 3, 1] + pose_sub[:, 4, 1]))
    sh_w = np.nanmedian(np.abs(pose_sub[:, 3, 0] - pose_sub[:, 4, 0]))
    if not (np.isfinite(sh_y) and np.isfinite(sh_w) and sh_w > 0.03):
        return s0, e0

    # Consider frames active when either wrist is raised above lap rest (sh_y + 1.15 * sh_w) or moving cleanly
    ly = np.where(np.isfinite(l_raw[:, 0, 1]), l_raw[:, 0, 1], pose_sub[:, 7, 1])
    ry = np.where(np.isfinite(r_raw[:, 0, 1]), r_raw[:, 0, 1], pose_sub[:, 8, 1])
    rest_thresh = sh_y + 0.90 * sh_w
    raised = (ly < rest_thresh) | (ry < rest_thresh)
    idx = np.where(raised)[0]
    if len(idx) >= 6:
        s = max(s0, int(idx[0]) - 2)
        e = min(e0, int(idx[-1]) + 3)
        if e - s >= 8:
            return s, e
    return s0, e0


def normalize_for_canvas(pose_xy: np.ndarray, lh_xy: np.ndarray, rh_xy: np.ndarray,
                         aspect: float = DEFAULT_ASPECT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = pose_xy.copy()
    l = lh_xy.copy()
    r = rh_xy.copy()
    # x is a fraction of the video width: scale by width/height so the body keeps its real proportions
    p[:, :, 0] *= aspect
    l[:, :, 0] *= aspect
    r[:, :, 0] *= aspect

    sh_l = p[:, 3, :]
    sh_r = p[:, 4, :]
    valid_sh = np.isfinite(sh_l[:, 0]) & np.isfinite(sh_r[:, 0])
    if np.any(valid_sh):
        center = 0.5 * (np.nanmedian(sh_l[valid_sh], axis=0) + np.nanmedian(sh_r[valid_sh], axis=0))
        sh_w = max(0.08, float(np.nanmedian(np.linalg.norm(sh_l[valid_sh] - sh_r[valid_sh], axis=-1))))
        cx, cy = float(center[0]), float(center[1])
    else:
        cx, cy, sh_w = 0.5 * aspect, 0.55, 0.3
    k = SHOULDER_UNITS / sh_w

    def to_box(arr: np.ndarray) -> np.ndarray:
        # Wide clip only keeps ints sane: hands resting below the frame stay where they are, not on the edge.
        out = np.empty_like(arr)
        out[:, :, 0] = np.clip((arr[:, :, 0] - cx) * k + SHOULDER_CENTER[0], -400, 1400)
        out[:, :, 1] = np.clip((arr[:, :, 1] - cy) * k + SHOULDER_CENTER[1], -400, 1400)
        return out

    return to_box(p), to_box(l), to_box(r)


def anatomical_tracks(npz: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Per-frame smoothed pose (T,33,2) and signer-left/right hands (T,21,2) via the live pipeline."""
    with np.load(npz) as d:
        t_ms, hands, labels, pose, size = d["t_ms"], d["hands"], d["hand_label"], d["pose"], d["size"]
    aspect = float(size[0]) / float(size[1])
    pipe = LandmarkPipeline()
    T = len(t_ms)
    p_out = np.full((T, 33, 2), np.nan, dtype=np.float32)
    l_out = np.full((T, 21, 2), np.nan, dtype=np.float32)
    r_out = np.full((T, 21, 2), np.nan, dtype=np.float32)
    for t in range(T):
        raw = [hands[t, i].astype(np.float64) for i in range(2) if np.isfinite(hands[t, i, 0, 0])]
        labs = [int(labels[t, i]) for i in range(2) if np.isfinite(hands[t, i, 0, 0])]
        raw_pose = pose[t] if np.isfinite(pose[t, 0, 0]) else None
        pipe.step(raw, labs, raw_pose, aspect, float(t_ms[t]))
        if pipe.pose is not None:
            p_out[t] = pipe.pose[:, :2]
        if pipe.hands[0] is not None:
            l_out[t] = pipe.hands[0][:, :2]
        if pipe.hands[1] is not None:
            r_out[t] = pipe.hands[1][:, :2]
    duration_ms = float(t_ms[-1] - t_ms[0]) if T > 1 else 1000.0
    return p_out, l_out, r_out, duration_ms, aspect


def main() -> None:
    clips = load_clips()
    if not clips:
        raise FileNotFoundError("Run training/extract_landmarks.py first.")
    model_labels = None
    if MODEL_JSON.exists():
        model_labels = set(json.loads(MODEL_JSON.read_text(encoding="utf-8"))["labels"])

    by_label: dict[str, list[dict]] = {}
    for c in clips:
        if model_labels is None or c["label"] in model_labels:
            by_label.setdefault(c["label"], []).append(c)

    signs_out: dict[str, dict] = {}
    for label in sorted(by_label.keys()):
        best_c, best_sc, best_tracks = None, -1e9, None
        for c in by_label[label][:6]:  # score a few takes, keep the clearest
            tracks = anatomical_tracks(LANDMARKS / c["file"])
            sc = clip_score(tracks[0], tracks[1], tracks[2])
            if sc > best_sc:
                best_c, best_sc, best_tracks = c, sc, tracks
        pose_xy, l_raw, r_raw, clip_ms, aspect = best_tracks
        p_raw = pose_xy[:, list(POSE_INDICES), :]

        a_s, a_e = active_stroke_slice(p_raw, l_raw, r_raw)
        p_sub = interpolate_nan_2d(p_raw[a_s:a_e])
        l_sub = fill_short_hand_gaps(l_raw[a_s:a_e])
        r_sub = fill_short_hand_gaps(r_raw[a_s:a_e])

        p_box, l_box, r_box = normalize_for_canvas(p_sub, l_sub, r_sub, aspect)

        t_len = len(p_box)
        sample_idx = np.linspace(0, max(0, t_len - 1), N_KEYFRAMES).round().astype(int)

        frames_out = []
        for idx in sample_idx:
            pf = [int(round(v)) if np.isfinite(v) else 500 for v in p_box[idx].reshape(-1)]
            mouth_x = int(round(0.5 * (pf[2] + pf[4])))
            mouth_y = int(round(0.5 * (pf[3] + pf[5])))
            pose_compact = [
                pf[0], pf[1],
                mouth_x, mouth_y,
                pf[6], pf[7],
                pf[8], pf[9],
                pf[10], pf[11],
                pf[12], pf[13],
                pf[14], pf[15],
                pf[16], pf[17],
                pf[18], pf[19],
                pf[20], pf[21],
            ]
            lh_ok = bool(np.all(np.isfinite(l_box[idx])))
            rh_ok = bool(np.all(np.isfinite(r_box[idx])))
            lh_flat = [int(round(v)) for v in l_box[idx].reshape(-1)] if lh_ok else None
            rh_flat = [int(round(v)) for v in r_box[idx].reshape(-1)] if rh_ok else None
            # Guarantee at least one hand landmark on edge frames via nearest valid frame
            if lh_flat is None and rh_flat is None:
                l_val = np.where(np.isfinite(l_box[:, 0, 0]))[0]
                r_val = np.where(np.isfinite(r_box[:, 0, 0]))[0]
                if len(r_val):
                    near = int(r_val[np.argmin(np.abs(r_val - idx))])
                    rh_flat = [int(round(v)) for v in r_box[near].reshape(-1)]
                elif len(l_val):
                    near = int(l_val[np.argmin(np.abs(l_val - idx))])
                    lh_flat = [int(round(v)) for v in l_box[near].reshape(-1)]
            frames_out.append({"p": pose_compact, "l": lh_flat, "r": rh_flat})

        # Measure activity in signing space (raised above lap AND wrist travel)
        sh_dist = float(np.mean(np.linalg.norm(p_box[:, 3, :] - p_box[:, 4, :], axis=-1)))
        body_scale = max(120.0, sh_dist)
        nose_mean = np.mean(p_box[:, 0, :], axis=0)
        center_mean = 0.5 * (np.mean(p_box[:, 3, :], axis=0) + np.mean(p_box[:, 4, :], axis=0))
        lap_y = float(center_mean[1]) + 1.05 * body_scale

        l_valid_idx = np.where(np.isfinite(l_box[:, 0, 0]))[0]
        r_valid_idx = np.where(np.isfinite(r_box[:, 0, 0]))[0]

        def hand_activity(pts: np.ndarray, valid_idx: np.ndarray) -> tuple[float, float, int]:
            if len(valid_idx) < 2:
                return 0.0, 0.0, 0
            w = pts[valid_idx, 0, :]
            travel = float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=-1)))
            raised = int(np.sum(w[:, 1] < lap_y))
            peak_raise = float(np.max(lap_y - w[:, 1]))
            return travel + 0.4 * max(0.0, peak_raise), travel, raised

        l_score, l_travel, l_raised = hand_activity(l_box, l_valid_idx)
        r_score, r_travel, r_raised = hand_activity(r_box, r_valid_idx)

        both_active = (
            l_raised >= max(3, t_len // 5)
            and r_raised >= max(3, t_len // 5)
            and min(l_score, r_score) > max(l_score, r_score) * 0.30
        )
        if both_active:
            handedness = "Both hands"
            use_r = r_score >= l_score
            v_idx = r_valid_idx if use_r else l_valid_idx
            h_pts = r_box if use_r else l_box
        elif r_score >= l_score and len(r_valid_idx):
            handedness = "Right hand"
            v_idx = r_valid_idx
            h_pts = r_box
        else:
            handedness = "Left hand"
            v_idx = l_valid_idx
            h_pts = l_box

        raised_idx = v_idx[h_pts[v_idx, 0, 1] < lap_y] if len(v_idx) else v_idx
        active_idx = raised_idx if len(raised_idx) >= 3 else v_idx
        traj = h_pts[active_idx, 0, :] if len(active_idx) else np.zeros((1, 2))
        core = traj[len(traj) // 5 : max(len(traj) // 5 + 1, (len(traj) * 4) // 5)] if len(traj) >= 5 else traj
        peak_pt = core[int(np.argmin(core[:, 1]))]
        peak_hand = h_pts[active_idx[len(active_idx) // 2]] if len(active_idx) else np.full((21, 2), np.nan)

        start_zone = analyze_zone(peak_pt, nose_mean, center_mean, body_scale)
        end_zone = analyze_zone(core[-1], nose_mean, center_mean, body_scale)
        motion_desc = analyze_motion(core if len(core) >= 4 else traj, body_scale)
        handshape_desc = describe_handshape(peak_hand)

        hand_phrase = "both hands" if handedness == "Both hands" else f"your {handedness.lower()}"
        step1 = f"Raise {hand_phrase} {start_zone} with {article_for(handshape_desc)} {handshape_desc}."
        step2 = f"Perform the sign: {motion_desc}."
        if end_zone != start_zone:
            step3 = f"Finish {end_zone} and hold steady (~0.4s) for recognition."
        else:
            step3 = "Hold the end pose steadily (~0.4s) before moving to the next word."

        nat_ms = int(round(clip_ms * t_len / max(1, len(pose_xy))))
        duration_ms = max(1400, min(3000, nat_ms))

        signs_out[label] = {
            "display": best_c["display"],
            "category": best_c["category"],
            "handedness": handedness,
            "handshape": handshape_desc,
            "startZone": start_zone,
            "motion": motion_desc,
            "steps": [step1, step2, step3],
            "durationMs": duration_ms,
            "frames": frames_out,
        }

    # Frames are most of the bytes: a small index lets the guide open at once on a first visit.
    OUT_FRAMES.mkdir(parents=True, exist_ok=True)
    for old in OUT_FRAMES.glob("*.json"):
        old.unlink()
    index = {}
    for label, entry in signs_out.items():
        (OUT_FRAMES / f"{label}.json").write_text(
            json.dumps({"frames": entry["frames"]}, separators=(",", ":")), encoding="utf-8")
        index[label] = {k: v for k, v in entry.items() if k != "frames"}
    OUT_GUIDE.write_text(
        json.dumps({"version": 4, "poseJoints": 10, "count": len(index), "signs": index}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Generated {OUT_GUIDE} ({OUT_GUIDE.stat().st_size / 1024:.1f} KB) and {len(index)} frame files in {OUT_FRAMES}.")


if __name__ == "__main__":
    main()
