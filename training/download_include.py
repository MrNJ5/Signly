"""Download INCLUDE holistic landmarks (matching daskoushik/include) and pack into dataset/include_holistic.npz."""

import io
import json
import os
import re
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
ZIP_PATH = DATASET_DIR / "swaptr_include.zip"
OUT_NPZ = DATASET_DIR / "include_holistic.npz"
OUT_META = DATASET_DIR / "include_meta.json"

SWAPTR_URL = "https://www.kaggle.com/api/v1/datasets/download/swaptr/indian-sign-language-mediapipe-holistic-landmarks"
DASKOUSHIK_URL = "https://www.kaggle.com/api/v1/datasets/download/daskoushik/include"
AI4BHARAT_BASE = "https://raw.githubusercontent.com/AI4Bharat/INCLUDE/master/train_test_paths"

SPECIAL_DISPLAY = {
    "biglarge": "Big / Large",
    "smalllittle": "Small / Little",
    "storeorshop": "Store / Shop",
    "streetorroad": "Street / Road",
    "raceethnicity": "Race (Ethnicity)",
    "youplural": "You (Plural)",
    "exmonsoon": "Monsoon",
    "howareyou": "How are you",
    "goodmorning": "Good Morning",
    "goodafternoon": "Good Afternoon",
    "goodevening": "Good Evening",
    "goodnight": "Good Night",
    "thankyou": "Thank You",
    "trainstation": "Train Station",
    "trainticket": "Train Ticket",
    "tshirt": "T-Shirt",
    "cellphone": "Cell Phone",
}


def alpha_key(s: str) -> str:
    return "".join(c for c in s if c.isalpha()).lower()


def fetch_daskoushik_catalog() -> dict[str, dict[str, str]]:
    """Read remote ZIP central directory of daskoushik/include (metadata only, ~500 KB)."""
    req = urllib.request.Request(DASKOUSHIK_URL, method="GET")
    with urllib.request.urlopen(req) as resp:
        url = resp.url
        length = int(resp.headers["Content-Length"])
    tail_size = min(length, 65558)
    tail = urllib.request.urlopen(
        urllib.request.Request(url, headers={"Range": f"bytes={length - tail_size}-{length - 1}"})
    ).read()
    loc = tail.rfind(b"PK\x06\x07")
    if loc >= 0:
        z64_off = struct.unpack("<Q", tail[loc + 8 : loc + 16])[0]
        z64 = urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": f"bytes={z64_off}-{z64_off + 55}"})
        ).read()
        cd_size, cd_offset = struct.unpack("<QQ", z64[40:56])
    else:
        idx = tail.rfind(b"PK\x05\x06")
        cd_size, cd_offset = struct.unpack("<II", tail[idx + 12 : idx + 20])
    cd = urllib.request.urlopen(
        urllib.request.Request(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})
    ).read()
    pos = 0
    catalog: dict[str, dict[str, str]] = {}
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        nl, el, cl = struct.unpack("<HHH", cd[pos + 28 : pos + 34])
        name = cd[pos + 46 : pos + 46 + nl].decode("utf-8", "replace")
        pos += 46 + nl + el + cl
        if not name.lower().endswith((".mov", ".mp4")):
            continue
        parts = name.split("/")
        cat = parts[1].replace("_", " ")
        folder = parts[-3] if parts[-2].lower() == "extra" else parts[-2]
        key = alpha_key(folder)
        if key == "monsoon":
            key = "exmonsoon"
        if key in SPECIAL_DISPLAY:
            display = SPECIAL_DISPLAY[key]
        else:
            raw = re.sub(r"^\s*(?:\d+|Ex)\.\s*", "", folder).strip()
            display = raw[0].upper() + raw[1:] if raw else key.title()
        catalog[key] = {"display": display, "category": cat, "folder": folder}
    return catalog


def fetch_ai4bharat_splits() -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """Fetch official AI4Bharat/INCLUDE train/val/test path lists."""
    by_label_stem: dict[tuple[str, str], str] = {}
    extra_by_stem: dict[str, str] = {}
    for split in ("train", "val", "test"):
        text = urllib.request.urlopen(f"{AI4BHARAT_BASE}/include_{split}.txt").read().decode("utf-8")
        for line in text.strip().splitlines():
            parts = line.strip().split("/")
            if len(parts) < 2:
                continue
            stem = parts[-1].rsplit(".", 1)[0].lower()
            folder = parts[-2]
            if folder.lower() == "extra" and len(parts) >= 3:
                lbl = alpha_key(parts[-3])
                by_label_stem[(lbl, stem)] = split
                extra_by_stem[stem] = split
            else:
                lbl = alpha_key(folder)
                by_label_stem[(lbl, stem)] = split
    return by_label_stem, extra_by_stem


def download_zip(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req) as resp:
        final_url = resp.url
        total = int(resp.headers["Content-Length"])

    existing = dest.stat().st_size if dest.exists() else 0
    if existing == total:
        print(f"ZIP already complete: {dest} ({total / 1e9:.2f} GB)")
        return
    if existing > total:
        dest.unlink()
        existing = 0

    mode = "ab" if existing > 0 else "wb"
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    print(f"Downloading {total / 1e9:.2f} GB to {dest} (resuming at {existing / 1e6:.1f} MB)...")
    dl_req = urllib.request.Request(final_url, headers=headers)
    downloaded = existing
    next_log = existing + 100 * 1024 * 1024
    with urllib.request.urlopen(dl_req) as resp, open(dest, mode) as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_log or downloaded == total:
                pct = 100.0 * downloaded / total
                print(f"  {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:.1f}%)", flush=True)
                next_log += 100 * 1024 * 1024


def parquet_to_arrays(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert one MediaPipe holistic parquet buffer to dense (T, 33, 3), (T, 21, 3), (T, 21, 3) float32."""
    table = pq.read_table(
        io.BytesIO(raw_bytes),
        columns=["frame", "type", "landmark_index", "x", "y", "z"],
    )
    t_col = table["frame"].to_numpy(zero_copy_only=False)
    type_col = table["type"].to_pandas().to_numpy()
    idx_col = table["landmark_index"].to_numpy(zero_copy_only=False)
    x_col = table["x"].to_numpy(zero_copy_only=False).astype(np.float32)
    y_col = table["y"].to_numpy(zero_copy_only=False).astype(np.float32)
    z_col = table["z"].to_numpy(zero_copy_only=False).astype(np.float32)

    n_frames = int(t_col.max()) + 1 if len(t_col) else 0
    pose = np.full((n_frames, 33, 3), np.nan, dtype=np.float32)
    lh = np.full((n_frames, 21, 3), np.nan, dtype=np.float32)
    rh = np.full((n_frames, 21, 3), np.nan, dtype=np.float32)

    for mask, target in (
        (type_col == "pose", pose),
        (type_col == "left_hand", lh),
        (type_col == "right_hand", rh),
    ):
        if np.any(mask):
            f = t_col[mask]
            li = idx_col[mask]
            target[f, li, 0] = x_col[mask]
            target[f, li, 1] = y_col[mask]
            target[f, li, 2] = z_col[mask]

    return pose, lh, rh


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_NPZ.exists() and OUT_META.exists():
        meta = json.loads(OUT_META.read_text(encoding="utf-8"))
        if len(meta.get("clips", [])) == 4284:
            print(f"Dataset already extracted: {OUT_NPZ} ({len(meta['clips'])} clips)")
            return

    print("Fetching daskoushik/include catalog & AI4Bharat splits...")
    catalog = fetch_daskoushik_catalog()
    by_label_stem, extra_by_stem = fetch_ai4bharat_splits()
    print(f"Catalog classes: {len(catalog)}")

    download_zip(SWAPTR_URL, ZIP_PATH)

    print("Extracting holistic landmarks directly from ZIP...")
    pose_chunks: list[np.ndarray] = []
    lh_chunks: list[np.ndarray] = []
    rh_chunks: list[np.ndarray] = []
    offsets = [0]
    clips = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        parquets = sorted(n for n in zf.namelist() if n.endswith(".parquet"))
        total_clips = len(parquets)
        print(f"Found {total_clips} parquet clips in archive.")
        for i, name in enumerate(parquets, 1):
            parts = name.split("/")
            cat_slug = parts[1]
            label_key = parts[2]
            stem = parts[-1].rsplit(".", 1)[0].lower()
            split = by_label_stem.get((label_key, stem)) or extra_by_stem.get(stem) or "train"

            raw = zf.read(name)
            pose, lh, rh = parquet_to_arrays(raw)
            pose_chunks.append(pose.astype(np.float16))
            lh_chunks.append(lh.astype(np.float16))
            rh_chunks.append(rh.astype(np.float16))
            offsets.append(offsets[-1] + pose.shape[0])

            info = catalog.get(label_key, {"display": label_key.title(), "category": cat_slug.replace("_", " ")})
            clips.append({
                "idx": i - 1,
                "label": label_key,
                "display": info["display"],
                "category": info["category"],
                "stem": stem,
                "split": split,
                "frames": int(pose.shape[0]),
            })
            if i % 500 == 0 or i == total_clips:
                print(f"  Processed {i}/{total_clips} clips...", flush=True)

    print("Concatenating and compressing NPZ...")
    pose_all = np.concatenate(pose_chunks, axis=0)
    lh_all = np.concatenate(lh_chunks, axis=0)
    rh_all = np.concatenate(rh_chunks, axis=0)
    offsets_arr = np.asarray(offsets, dtype=np.int32)

    np.savez_compressed(
        OUT_NPZ,
        pose=pose_all,
        left_hand=lh_all,
        right_hand=rh_all,
        offsets=offsets_arr,
    )
    OUT_META.write_text(
        json.dumps(
            {
                "clips": clips,
                "labels": sorted({c["label"] for c in clips}),
                "catalog": catalog,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB) with {len(clips)} clips.")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print(f"Removed temporary archive {ZIP_PATH} to save disk space.")


if __name__ == "__main__":
    main()
