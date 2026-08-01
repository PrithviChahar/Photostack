# PhotoStack

AI-powered photo management platform: duplicate detection, categorization, face
clustering, and natural-language search over large photo libraries.

## Stack

FastAPI, PostgreSQL (Docker), SQLAlchemy, FAISS, CLIP, InsightFace.

## Setup

```bash
conda create -n photostack python=3.12 -y
conda activate photostack
docker compose up -d
pip install -r requirements.txt
python -m scripts.init_db
uvicorn app.main:app --port 8000
```

Then open http://localhost:8000/health — should return `{"status": "ok"}`.

## Layout

- `app/` — FastAPI application (config, db, models, API routes)
- `scripts/` — one-off maintenance scripts (run with `python -m scripts.<name>`)
- `data/raw/` — downloaded test datasets (gitignored, regenerable)
- `data/processed/` — exported embeddings and batch outputs (gitignored)

## Test data

`scripts/download_datasets.py` builds the labeled library under `data/raw/`:
faces (LFW, folder = identity), documents (RVL-CDIP, folder = class), receipts
and prescriptions (synthetic, labels.csv ground truth), general (COCO scenes),
variants (near-duplicates of real images, labels.csv ground truth).

Caveat: COCO `general/` images have no hard ground-truth labels for the
travel/pets/other 3-way split — those are inferred from COCO's object classes,
so don't claim a precise accuracy number for that split.
