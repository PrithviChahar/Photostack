# PhotoStack

AI-powered photo management platform: duplicate detection, categorization, face
clustering, and natural-language search over large photo libraries. Connects
to local directories and Google Photos.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full architecture diagram,
design decisions, and verified accuracy metrics.

## Features

| Requirement | Implementation |
|---|---|
| Connect to Google Photos + local storage | Google Photos Picker API (OAuth) + recursive local directory scanner |
| Scale to 100,000+ images | FAISS indexing, batched/idempotent ingestion, sharded thumbnail storage |
| Exact + near-duplicate detection | SHA-256 (exact) + perceptual hash/SSIM/IoU (near-duplicate) |
| Categorization (7 categories) | CLIP zero-shot + OCR boost for document-family categories |
| Face grouping | InceptionResNetV1 embeddings + agglomerative clustering |
| Natural-language search | CLIP text-image similarity via FAISS |
| Docker + automated tests | Docker Compose stack, 19-test pytest suite |

## Stack

FastAPI, PostgreSQL (Docker), SQLAlchemy, FAISS, CLIP, InceptionResNetV1
(facenet-pytorch), Tesseract OCR.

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

### Environment variables

Copy `.env.example` to `.env` and fill in:

```
DATABASE_URL=postgresql+psycopg://...       # defaults work with docker compose up -d
GOOGLE_CLIENT_ID=                            # from Google Cloud Console > Google Auth Platform > Clients
GOOGLE_CLIENT_SECRET=
GOOGLE_REDIRECT_URI=http://localhost:8001/auth/google/callback
```

Google credentials are only required for the Google Photos connector — the
rest of the app (local ingestion, dedup, categorization, search, face
clustering) works without them.

## Layout

- `app/` — FastAPI application (config, db, models, API routes)
- `scripts/` — one-off maintenance scripts (run with `python -m scripts.<name>`)
- `data/raw/` — downloaded test datasets (gitignored, regenerable)
- `data/processed/` — exported embeddings and batch outputs (gitignored)

## Building the photo library

Run these in order to go from an empty database to a fully searchable,
categorized, face-clustered library:

```bash
python -m scripts.download_datasets   # populates data/raw/ with test images
python -m scripts.scan                # ingests files: hash, EXIF, thumbnail -> DB
python -m scripts.find_duplicates     # near-duplicate detection (SHA + pHash/SSIM/IoU)
python -m scripts.embed_clip          # CLIP embeddings -> FAISS index (enables search)
python -m scripts.categorize          # assigns one of the 7 categories per photo
python -m scripts.cluster_faces       # groups photos by detected face
```

Each script is idempotent — re-running only processes new/changed files. Use
`--force` on `scripts.scan` to re-process existing files after a logic
change.

### Connecting Google Photos

Requires a Google Cloud project with the **Google Photos Picker API**
enabled and an OAuth client configured (see `ARCHITECTURE.md` §3.2 for why
this uses the Picker API rather than the Library API). With credentials in
`.env`:

```bash
python -m scripts.picker login          # opens a browser to authorize; one-time
python -m scripts.picker create         # starts a picker session, prints a URL
#   -> open the URL, select photos in the Google Photos UI, click Done
python -m scripts.picker wait <id>      # polls until your selection is ready
python -m scripts.picker import <id>    # downloads selected photos, ingests them
```

Imported photos are tagged `source="google_photos"` in the database and flow
through the exact same dedup/categorize/embed/cluster pipeline as local
files — run the batch scripts above afterward to fold them in.

## API usage

Full interactive docs (Swagger UI) are available at `http://localhost:8000/docs`
once the server is running. Key endpoints:

```bash
# Health check
curl http://localhost:8000/health

# Natural-language search
curl "http://localhost:8000/search?q=receipt+from+2024"

# Find images similar to a given photo (e.g. duplicates)
curl "http://localhost:8000/search/similar/2784"

# List all detected face clusters (people groups)
curl http://localhost:8000/clusters

# Get photos in a specific face cluster
curl http://localhost:8000/clusters/0

# Photos filtered by category (via the search endpoint's category filter)
curl "http://localhost:8000/search?q=receipt&category=receipts"

# Google Photos: check connection status
curl http://localhost:8000/auth/google/status

# Google Photos: start login flow (open in browser, not curl)
open http://localhost:8000/auth/google/login
```

Thumbnails referenced in API responses are served at `/thumbs/<shard>/<sha256>.jpg`
(sharded by hash prefix).

## Testing

```bash
python -m pytest              # local, against conda env
docker compose exec api python -m pytest   # inside the container
```

19 tests covering: near-duplicate detection against `variants/labels.csv`
ground truth, categorization accuracy against `documents/`, `receipts/`, and
`prescriptions/` ground truth, and API endpoint behavior (heavy model loads
are mocked, so tests run in seconds with no GPU required). Tests run
against an isolated `photostack_test` database, created and dropped per run.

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
- **Scale demonstrated at ~2,800 images, architected for 100,000+** — see
  `ARCHITECTURE.md` §6 for scaling considerations at that target size.
- **Google Photos connector tested with a small number of real photos**
  through the live OAuth + Picker flow; not stress-tested at large import
  volumes.

  Author :
 Prithvi Chahar
