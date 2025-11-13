#!/usr/bin/env python3
import argparse
import csv
import random
import shutil
from pathlib import Path
import numpy as np
from tqdm import tqdm

POSSIBLE_EXTS = [".mp4", ".mov", ".m4v", ".avi", ".mkv"]

# ---------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def check_paths(csv_path: Path, source_dir: Path, out_root: Path):
    """Validate all key paths before any processing begins."""
    print("\n[Checking Paths...]")

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {csv_path.suffix}")

    if not source_dir.exists():
        raise FileNotFoundError(f"Source video folder not found: {source_dir}")
    if not any(source_dir.iterdir()):
        raise FileNotFoundError(f"No files found in source video folder: {source_dir}")

    ensure_dir(out_root)
    ensure_dir(out_root / "preprocess" / "iSign")
    ensure_dir(out_root / "dataset" / "iSign")

    print("[OK] All base paths verified.\n")

def read_csv(csv_path: Path):
    rows = []
    seen = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        assert "uid" in r.fieldnames and "text" in r.fieldnames, \
            "CSV must have 'uid' and 'text' columns"

        for idx, row in enumerate(r):
            uid = (row["uid"] or "").strip()
            txt = (row["text"] or "").strip()
            if not uid:
                raise ValueError(f"Row {idx}: empty uid")
            if uid in seen:
                raise ValueError(f"Duplicate uid in CSV: {uid}")
            seen.add(uid)
            rows.append({"uid": uid, "text": txt})

    print(f"[OK] CSV loaded: {len(rows)} rows, {len(seen)} unique UIDs.")
    return rows

def split_rows(rows, train=0.8, dev=0.1, seed=42):
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_train = int(n * train)
    n_dev = int(n * dev)
    return {
        "train": rows[:n_train],
        "dev": rows[n_train:n_train + n_dev],
        "test": rows[n_train + n_dev:]
    }

def find_source_video(source_dir: Path, uid: str, preferred_ext: str | None):
    # Exact match first
    if preferred_ext:
        p = source_dir / f"{uid}{preferred_ext}"
        if p.exists():
            return p
    # Try any of the known extensions
    for ext in POSSIBLE_EXTS:
        p = source_dir / f"{uid}{ext}"
        if p.exists():
            return p
    # Fallback: prefix match
    for p in source_dir.iterdir():
        if p.is_file() and p.stem.startswith(uid):
            return p
    return None

def move_video(src: Path, dst: Path):
    ensure_dir(dst.parent)
    if dst.exists():
        return
    shutil.move(str(src), str(dst))

def build_annos(split_rows_dict, out_preprocess_root: Path):
    ensure_dir(out_preprocess_root)
    for mode, rows in split_rows_dict.items():
        data_list = []
        for r in rows:
            uid = r["uid"]
            txt = r["text"]
            item = {
                "fileid": uid,
                "folder": uid,
                "text": txt,
                "gloss": "",
                "lang": "English",
                "en_text": txt
            }
            data_list.append(item)

        data_indexed = {i: data_list[i] for i in range(len(data_list))}
        np.save(out_preprocess_root / f"{mode}_info_ml.npy", data_indexed, allow_pickle=True)
        print(f"[OK] Saved annotations for {mode} ({len(data_list)} samples).")

def build_video_tree_by_move(split_rows_dict, source_vid_dir: Path, dst_video_root: Path, preferred_ext: str | None):
    base = dst_video_root / "features" / "fullFrame-256x256px"
    csv_uids = {r["uid"] for rows in split_rows_dict.values() for r in rows}
    missing, moved = [], set()

    all_rows = [r for rows in split_rows_dict.values() for r in rows]
    print(f"\n[Moving {len(all_rows)} videos into SpaMo structure...]\n")

    for r in tqdm(all_rows, desc="Progress", unit="video"):
        uid = r["uid"]
        if uid in moved:
            continue
        src = find_source_video(source_vid_dir, uid, preferred_ext)
        if src is None:
            missing.append(uid)
            continue
        dst = base / uid / f"{uid}{src.suffix.lower()}"
        move_video(src, dst)
        moved.add(uid)

    extras = []
    for p in source_vid_dir.iterdir():
        if p.is_file() and p.stem not in csv_uids:
            extras.append(p.name)

    print(f"\n[Done] Moved {len(moved)} videos.")
    if missing:
        print(f"[WARN] Missing {len(missing)} videos (uids in CSV but file not found).")
    if extras:
        print(f"[INFO] {len(extras)} extra files in source not listed in CSV.")
    return missing, extras

# ---------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build iSign dataset tree (move videos) for SpaMo.")
    ap.add_argument("--csv", required=True, help="Path to CSV with columns: uid,text")
    ap.add_argument("--videos", required=True, help="Folder with all source videos")
    ap.add_argument("--out_root", default=".", help="Root of your SpaMo repo (creates ./preprocess/iSign & ./dataset/iSign)")
    ap.add_argument("--ext", default=".mp4", help="Preferred extension to try first")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--dev_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv_path = Path(args.csv).resolve()
    source_dir = Path(args.videos).resolve()
    out_root = Path(args.out_root).resolve()

    # 1️⃣ Check all paths up front
    check_paths(csv_path, source_dir, out_root)

    # 2️⃣ Load CSV and split
    rows = read_csv(csv_path)
    splits = split_rows(rows, train=args.train_ratio, dev=args.dev_ratio, seed=args.seed)

    # 3️⃣ Build annotation files
    preprocess_root = out_root / "preprocess" / "iSign"
    build_annos(splits, preprocess_root)

    # 4️⃣ Move videos
    video_root = out_root / "dataset" / "iSign"
    preferred_ext = args.ext if args.ext.startswith(".") else f".{args.ext}"
    missing, extras = build_video_tree_by_move(splits, source_dir, video_root, preferred_ext)

    # 5️⃣ Summary
    print("\n================ SUMMARY ================")
    print(f"CSV total videos: {len(rows)}")
    print(f"Moved successfully: {len(rows) - len(missing)}")
    print(f"Missing videos: {len(missing)}")
    if missing:
        print("Missing UIDs:", ", ".join(missing[:10]), "..." if len(missing) > 10 else "")
    print(f"Extras in source: {len(extras)}")
    print("=========================================")
    print("\nNEXT STEPS:")
    print(" • Extract ViT and MAE features pointing to ./dataset/iSign and ./preprocess/iSign")
    print(" • Update YAML feat_root/mae_feat_root paths (vit_feat_iSign / mae_feat_iSign)")
    print(" • Start training SpaMo on iSign!\n")

if __name__ == "__main__":
    main()
