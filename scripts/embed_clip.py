"""Embed all photos with CLIP and build a FAISS cosine index.

Loads every photo row from the database, encodes it with
openai/clip-vit-base-patch32 (Hugging Face transformers), L2-normalizes,
and writes:

  data/processed/clip/ids.npy     - photo ids aligned with index rows
  data/processed/clip/vectors.npy - raw embedding matrix (backup/save)
  data/processed/clip/index.faiss - FAISS IndexFlatIP (cosine)

Runs on CUDA if available, CPU otherwise - the same script works locally
(demo scale) and on Colab (100k+ scale). Re-running rebuilds from the
current database contents.

Usage:
    python -m scripts.embed_clip
"""

import sys
from pathlib import Path

import numpy as np

from app.db import SessionLocal
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "clip"
MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512
BATCH_SIZE = 64


def main() -> int:
    try:
        import torch
        import torch.nn.functional as F
        import faiss
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        print(f"missing dependency ({exc.name}) - run: pip install torch transformers faiss-cpu")
        return 1

    db = SessionLocal()
    try:
        photos = db.query(Photo).all()
    finally:
        db.close()
    if not photos:
        print("no photos in the database - run scripts.scan first")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"embedding {len(photos)} photos with {MODEL_NAME} on {device}")

    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    vectors = np.empty((len(photos), EMBED_DIM), dtype=np.float32)
    ids = np.array([p.id for p in photos], dtype=np.int64)
    for start in range(0, len(photos), BATCH_SIZE):
        batch = photos[start : start + BATCH_SIZE]
        from PIL import Image

        images = [Image.open(p.path).convert("RGB") for p in batch]
        with torch.inference_mode():
            inputs = processor(images=images, return_tensors="pt").to(device)
            emb = model.get_image_features(pixel_values=inputs["pixel_values"]).pooler_output
            emb = F.normalize(emb, dim=-1)
        vectors[start : start + len(batch)] = emb.cpu().numpy()
        if (start // BATCH_SIZE) % 8 == 0:
            print(f"  ...{start + len(batch)}/{len(photos)} embedded")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "ids.npy", ids)
    np.save(OUT_DIR / "vectors.npy", vectors)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)
    faiss.write_index(index, str(OUT_DIR / "index.faiss"))
    print(f"wrote ids.npy, vectors.npy, index.faiss to {OUT_DIR}")

    queries = [
        "a close-up portrait photo of a person",
        "a receipt from a store",
        "a medical prescription",
        "a memo or invoice document",
        "an outdoor scene",
    ]
    with torch.inference_mode():
        inputs = processor(text=queries, padding=True, truncation=True, return_tensors="pt").to(device)
        q_emb = F.normalize(
            model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).pooler_output,
            dim=-1,
        )
    scores, hits = index.search(q_emb.cpu().numpy(), k=3)
    by_id = {p.id: p.path for p in photos}
    for q, row, score_row in zip(queries, hits, scores):
        top = [f"{Path(by_id[ids[pos]]).name}({s:.2f})" for pos, s in zip(row, score_row)]
        print(f"query '{q}': {', '.join(top)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
