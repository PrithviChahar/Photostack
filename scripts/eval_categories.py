"""Evaluate zero-shot categorization against known ground truth.

Ground truth is derived from folder structure:
  faces/*                 -> people      (LFW)
  documents/<folder>/*    -> documents   (RVL-CDIP-style)
  receipts/*              -> receipts    (labels.csv)
  prescriptions/*         -> prescriptions (labels.csv)

Variants (derived copies) and general (COCO, no hard labels) are excluded
from the accuracy table. Reports per-category recall, overall accuracy and
a confusion matrix for CLIP-only vs CLIP+OCR.

Usage:
    python -m scripts.eval_categories
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from app.db import SessionLocal
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["documents", "prescriptions", "receipts", "people", "travel", "pets", "other"]
GT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}


def ground_truth(path: str) -> str | None:
    parts = Path(path).parts
    for i, part in enumerate(parts):
        if part == "faces" and i + 1 < len(parts):
            return "people"
        if part == "documents" and i + 1 < len(parts):
            return "documents"
        if part == "receipts" and i + 1 < len(parts):
            return "receipts"
        if part == "prescriptions" and i + 1 < len(parts):
            return "prescriptions"
    return None


def report(label: str, labels: np.ndarray, gt_idx: np.ndarray, gt: np.ndarray) -> None:
    n = len(gt)
    correct = (labels[gt_idx] == gt).sum()
    per = []
    for cat in CATEGORIES:
        mask = gt == GT_INDEX[cat]
        if mask.sum() == 0:
            continue
        acc = (labels[gt_idx][mask] == GT_INDEX[cat]).sum() / mask.sum()
        per.append((cat, acc, int(mask.sum())))
    print(f"\n=== {label} ===")
    print(f"overall accuracy: {correct / n:.1%} ({correct}/{n})")
    for cat, acc, cnt in per:
        print(f"  {cat:14s} {acc:6.1%}  (n={cnt})")


def confusion(labels: np.ndarray, gt_idx: np.ndarray, gt: np.ndarray) -> None:
    present = [c for c in CATEGORIES if (gt == GT_INDEX[c]).sum() > 0]
    n = len(present)
    mat = np.zeros((n, len(CATEGORIES)), dtype=int)
    for i, cat in enumerate(present):
        mask = gt == GT_INDEX[cat]
        sub = labels[gt_idx][mask]
        for j, pred in enumerate(CATEGORIES):
            mat[i, j] = int((sub == GT_INDEX[pred]).sum())
    header = "gt \\ pred   " + "".join(f"{c[:10]:>11}" for c in CATEGORIES)
    print("\nconfusion matrix (CLIP+OCR final):")
    print(header)
    for i, cat in enumerate(present):
        print(f"{cat[:10]:>11} " + "".join(f"{v:>11}" for v in mat[i]))


def main() -> int:
    base = PROJECT_ROOT / "data" / "processed"
    if not (base / "categories.npy").exists():
        print("run scripts.categorize first")
        return 1
    final_scores = np.load(base / "categories.npy")
    clip_scores = np.load(base / "clip_scores.npy")
    ids = np.load(base / "clip" / "ids.npy")
    n = len(ids)

    db = SessionLocal()
    try:
        photos = db.query(Photo).all()
    finally:
        db.close()
    by_id = {p.id: p.path for p in photos}

    gt_idx, gt = [], []
    unverified = Counter()
    for i, pid in enumerate(ids):
        path = by_id.get(int(pid))
        if path is None:
            continue
        label = ground_truth(path)
        if label is None:
            unverified["general" if "\\general\\" in path else ("variants" if "\\variants\\" in path else "other")] += 1
            continue
        gt_idx.append(i)
        gt.append(GT_INDEX[label])
    gt_idx = np.array(gt_idx)
    gt = np.array(gt)

    labels_clip = clip_scores.argmax(axis=1)
    labels_final = final_scores.argmax(axis=1)

    print(f"ground truth rows: {len(gt)}  (excluded from table: {dict(unverified)})")
    report("CLIP only", labels_clip, gt_idx, gt)
    report("CLIP + OCR", labels_final, gt_idx, gt)
    confusion(labels_final, gt_idx, gt)

    flips = np.where(labels_clip != labels_final)[0]
    if len(flips):
        changed = flips[np.isin(flips, gt_idx)]
        if len(changed):
            pos = np.where(np.isin(gt_idx, changed))[0]
            clip_ok = labels_clip[gt_idx[pos]] == gt[pos]
            final_ok = labels_final[gt_idx[pos]] == gt[pos]
            print(f"\nOCR changed {len(changed)} ground-truth predictions: "
                  f"{int((final_ok & ~clip_ok).sum())} fixed, "
                  f"{int((clip_ok & ~final_ok).sum())} broke, "
                  f"{int((clip_ok == final_ok).sum())} label-for-label unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
