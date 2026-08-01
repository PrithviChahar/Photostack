"""Semantic search over the CLIP FAISS index.

Shared by the CLI (scripts/search.py) and the FastAPI endpoint
(app/routers/search.py). The CLIP model, processor, index and id mapping
are loaded lazily once per process.
"""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLIP_DIR = PROJECT_ROOT / "data" / "processed" / "clip"

_index = None
_ids: np.ndarray | None = None
_model = None
_processor = None


def _load():
    global _index, _ids, _model, _processor
    if _index is not None:
        return
    import faiss
    import torch
    from transformers import CLIPModel, CLIPProcessor

    _index = faiss.read_index(str(CLIP_DIR / "index.faiss"))
    _ids = np.load(CLIP_DIR / "ids.npy")
    _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def _text_vector(query: str) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    _load()
    inputs = _processor(text=[query], padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        vec = F.normalize(
            _model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).pooler_output,
            dim=-1,
        )
    return vec.numpy()[0]


def thumbnail_url(path: str | None) -> str | None:
    """Map a stored thumbnail path to the /thumbs mount URL."""
    if not path:
        return None
    rel = Path(path).as_posix()
    prefix = "data/processed/thumbs/"
    if rel.startswith(prefix):
        rel = rel[len(prefix):]
    return "/thumbs/" + rel


def _to_result(db, pos: int, score: float) -> dict:
    from app.models import Photo

    photo = db.get(Photo, int(_ids[pos]))
    if photo is None:
        return None
    return {
        "id": photo.id,
        "path": photo.path,
        "filename": Path(photo.path).name,
        "category": photo.category,
        "score": float(score),
        "thumbnail": thumbnail_url(photo.thumbnail_path),
    }


def search(query: str, k: int = 10, category: str | None = None, db=None) -> list[dict]:
    """Text search: nearest photos to the query embedding, optionally filtered."""
    _load()
    q = _text_vector(query)
    scores, hits = _index.search(q.reshape(1, -1), min(k * 8, _index.ntotal))
    results = []
    for pos, score in zip(hits[0], scores[0]):
        if pos < 0:
            break
        if category:
            from app.models import Photo

            photo = db.get(Photo, int(_ids[pos]))
            if photo is None or photo.category != category:
                continue
        result = _to_result(db, int(pos), float(score))
        if result is None:
            continue
        results.append(result)
        if len(results) >= k:
            break
    return results


def search_similar(photo_id: int, k: int = 10, db=None) -> list[dict] | None:
    """Image search: nearest photos by embedding to a given photo."""
    _load()
    match = np.where(_ids == photo_id)[0]
    if len(match) == 0:
        return None
    vec = _index.reconstruct(int(match[0]))
    scores, hits = _index.search(vec.reshape(1, -1), k + 1)
    results = []
    for pos, score in zip(hits[0], scores[0]):
        if pos < 0 or int(pos) == int(match[0]):
            continue
        result = _to_result(db, int(pos), float(score))
        if result is not None:
            results.append(result)
        if len(results) >= k:
            break
    return results
