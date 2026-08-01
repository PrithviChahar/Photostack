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
