# PhotoStack

AI-powered photo management platform: duplicate detection, categorization, face
clustering, and natural-language search over large photo libraries.

## Stack

FastAPI, PostgreSQL (Docker), SQLAlchemy, FAISS, CLIP, InceptionResNetV1
(facenet-pytorch).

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

### Docker (full stack)

```bash
docker compose up --build        # Postgres + API on http://localhost:8000
docker compose exec api python -m pytest   # test suite (no GPU, no model downloads)
```

The API container mounts `./data` read-write so the CLI batch scripts
(`python -m scripts.embed_clip`, etc., run from the conda env) and the
containerized API share the same thumbs/index artifacts. Tables are created
automatically at API startup. Google OAuth through the container needs
`GOOGLE_REDIRECT_URI` in `.env` to match the mapped port (and the matching
authorized redirect URI in the Google Cloud console).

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

## Known limitations

- **Face clustering can false-merge distinct people on low-resolution
  crops.** A 250px Google Photos import of Shashi Tharoor was merged into the
  Vladimir_Putin cluster (49 photos, already containing one Donald Rumsfeld
  photo): its embedding sat at mean cosine distance 0.543 from that cluster
  against the 0.55 average-linkage merge threshold, while sitting at 0.933
  from the rest of the corpus. This is a known InceptionResNetV1 failure
  mode on visually similar middle-aged men at low resolution, not a pipeline
  bug — the clustering ran exactly as specified (a singleton cluster would
  have been the expected outcome). The threshold trade-off was evaluated
  (0.45 fragments 18 identities; 0.55 keeps purity 99.6% with 3 false
  merges on a 51-identity ground truth) and 0.55 was accepted.
- **pHash duplicate detection misses rotation of text pages.** Variants
  beyond the pHash candidate range (e.g. rotation of text-heavy pages) are
  reported as boundary-case misses, not failures.
