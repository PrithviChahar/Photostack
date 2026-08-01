"""Face detection, embedding and clustering.

Pipeline:
  1. Load photos (default: everything under data/raw/faces - LFW-style).
  2. Detect faces with an OpenCV Haar cascade, crop with margin, square.
  3. Embed crops with InceptionResNetV1 (VGGFace2, 512-d) - a proper
     identity metric, unlike CLIP.
  4. Cluster the L2-normalized embeddings with average-linkage
     agglomerative clustering on cosine distance (resists the density
     chaining that DBSCAN suffers from on this bimodal distribution).
  5. Write face_cluster_id back to the photo table.

Crops and embeddings are cached in data/processed/faces so re-runs with
different cluster parameters skip detection/embedding.

Usage:
    python -m scripts.cluster_faces --threshold 0.55
    python -m scripts.cluster_faces --force   # redo detection
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from app.db import SessionLocal, ensure_schema
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "faces"
CROP_DIR = OUT_DIR / "crops"
IDS_PATH = OUT_DIR / "ids.npy"
VECTORS_PATH = OUT_DIR / "vectors.npy"
CROP_SIZE = 160
MARGIN = 0.2


def photos_to_process(db, source: str) -> list[Photo]:
    rows = db.query(Photo).all()
    if source == "faces":
        selected = [
            p for p in rows
            if "\\faces\\" in p.path or "\\google_photos\\" in p.path
        ]
    elif source == "category":
        selected = [p for p in rows if p.category == "people"]
    else:
        raise ValueError(f"unknown source: {source}")
    selected.sort(key=lambda p: p.id)
    return selected


def detect_and_crop(path: Path) -> np.ndarray | None:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(max(w, h) * MARGIN)
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(img.shape[1], x + w + m), min(img.shape[0], y + h + m)
    crop = img[y0:y1, x0:x1]
    side = max(crop.shape[0], crop.shape[1])
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    return cv2.resize(canvas, (CROP_SIZE, CROP_SIZE))


def build_embeddings(db, source: str, force: bool) -> tuple[np.ndarray, np.ndarray]:
    photos = photos_to_process(db, source)
    if not force and IDS_PATH.exists() and VECTORS_PATH.exists():
        ids = np.load(IDS_PATH)
        vectors = np.load(VECTORS_PATH)
        cached = set(ids.tolist())
        todo = [p for p in photos if int(p.id) not in cached]
        if not todo:
            print(f"reusing cached embeddings: {len(ids)} faces (--force to redo)")
            return ids, vectors
        print(f"cached embeddings: {len(ids)} faces; embedding {len(todo)} new photo(s)")
        new_ids, new_vectors = embed_photos(todo)
        if len(new_ids) == 0:
            return ids, vectors
        ids = np.concatenate([ids, new_ids])
        vectors = np.concatenate([vectors, new_vectors])
        np.save(IDS_PATH, ids)
        np.save(VECTORS_PATH, vectors)
        print(f"total faces cached: {len(ids)}")
        return ids, vectors

    print(f"detecting faces in {len(photos)} photos (Haar cascade)")
    return embed_photos(photos)


def embed_photos(photos) -> tuple[np.ndarray, np.ndarray]:
    """Detect and embed faces for the given photos (crops cached on disk)."""
    import cv2
    import torch
    from facenet_pytorch import InceptionResnetV1

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    model = InceptionResnetV1(pretrained="vggface2").eval()

    ids, vectors = [], []
    detected = missed = 0
    for pos, photo in enumerate(photos):
        crop = detect_and_crop(Path(photo.path))
        if crop is None:
            missed += 1
            continue
        detected += 1
        crop_path = CROP_DIR / f"{photo.id}.jpg"
        if not crop_path.exists():
            cv2.imwrite(str(crop_path), crop)
        with torch.inference_mode():
            tensor = torch.from_numpy(crop).permute(2, 0, 1).float().div_(127.5).sub_(1).unsqueeze(0)
            emb = model(tensor).squeeze(0)
            emb = emb / emb.norm()
        ids.append(photo.id)
        vectors.append(emb.numpy())
        if pos % 500 == 0:
            print(f"  ...{pos}/{len(photos)}")
    if not ids:
        print("no faces detected - nothing to cluster")
        return np.array([], dtype=np.int64), np.zeros((0, 512), dtype=np.float32)

    ids = np.array(ids, dtype=np.int64)
    vectors = np.stack(vectors).astype(np.float32)
    np.save(IDS_PATH, ids)
    np.save(VECTORS_PATH, vectors)
    print(f"faces detected: {detected}, missed: {missed}")
    return ids, vectors


def cluster(vectors: np.ndarray, threshold: float, min_samples: int) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    labels = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        linkage="average",
        metric="cosine",
    ).fit_predict(vectors)
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Cluster faces by identity")
    parser.add_argument("--source", choices=["faces", "category"], default="faces")
    parser.add_argument("--threshold", type=float, default=0.55,
                        help="average-linkage cosine distance threshold (facenet embeddings: "
                             "intra-person ~0.30, inter-person ~0.97)")
    parser.add_argument("--min-samples", type=int, default=1, help="unused, kept for CLI compat")
    parser.add_argument("--force", action="store_true", help="redo detection/embedding")
    args = parser.parse_args()

    ensure_schema()
    db = SessionLocal()
    try:
        ids, vectors = build_embeddings(db, args.source, args.force)
        if len(ids) == 0:
            return 1
        labels = cluster(vectors, args.threshold, args.min_samples)
    finally:
        db.close()

    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    n_noise = int((labels == -1).sum())
    print(f"agglomerative(avg-link, threshold={args.threshold}): "
          f"{n_clusters} clusters, {n_noise} noise, {len(labels) - n_noise} assigned")

    db = SessionLocal()
    try:
        fresh = {p.id: p for p in db.query(Photo).all()}
        for photo_id, label in zip(ids, labels):
            photo = fresh.get(int(photo_id))
            if photo is None:
                continue
            photo.face_cluster_id = int(label)
        db.commit()
    finally:
        db.close()

    np.save(OUT_DIR / "labels.npy", labels)
    print(f"wrote face_cluster_id for {len(ids)} photos, artifacts in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
