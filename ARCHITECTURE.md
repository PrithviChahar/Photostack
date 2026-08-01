# PhotoStack — Architecture & Design Decisions

## 1. Overview

PhotoStack is an AI-powered photo management platform that ingests photos from
local directories and Google Photos, then runs them through a pipeline that
detects duplicates, categorizes content, groups people by face, and exposes
natural-language search — all behind a FastAPI backend, containerized with
Docker Compose.

## 2. Architecture

```mermaid
flowchart TB
    subgraph Sources
        A[Local directories]
        B[Google Photos<br/>Picker API]
    end

    A --> C[Ingestion service<br/>hashing, EXIF, thumbnails]
    B --> C

    C --> D[Dedup engine<br/>SHA-256 + pHash + SSIM/IoU]
    C --> E[Categorizer<br/>CLIP zero-shot + OCR]
    C --> F[Face engine<br/>InceptionResNetV1 + clustering]

    D --> G[(Postgres<br/>metadata, categories, face IDs)]
    E --> G
    F --> G
    E --> H[(FAISS index<br/>CLIP embeddings)]

    G --> I[FastAPI layer<br/>search, dedup, people, categories]
    H --> I

    I --> J[Client / API consumers]
```

Two ingestion sources feed one shared pipeline — a photo's origin (local vs.
Google Photos) is tracked as a `source` field, but every photo goes through
identical hashing, categorization, embedding, and clustering logic. This was
a deliberate choice (see §3) to avoid maintaining two parallel code paths.

## 3. Key design decisions and why

### 3.1 One ingestion pipeline, not two
Google Photos imports are tagged `source="google_photos"` and pushed through
the *same* `process_file` function used for local files (parameterized with
source and capture-time), rather than a separate ingestion path. This avoids
duplicating hashing/thumbnail/EXIF logic and guarantees Google-imported
photos get identical treatment in every downstream stage (dedup,
categorization, clustering) — proven, not assumed: a Google-imported test
photo was independently confirmed to get a category, a CLIP embedding, and a
face-cluster assignment through the exact same batch jobs as local photos.

### 3.2 Google Photos: Picker API, not Library API
Google removed bulk, unattended library access in March 2025. Building
against the Library API would have meant building on a foundation Google no
longer supports for this use case. The Picker API — where the user
explicitly selects photos/albums each session via a Google-hosted UI — is
the only currently supported way to import a user's existing library
content, so the connector, OAuth scopes, and ingestion flow were built
around that constraint from the start rather than discovered as a blocker
mid-build.

### 3.3 Exact-dup vs. near-dup as two distinct signals
- **Exact duplicates**: SHA-256 over raw file bytes. Fast, deterministic,
  zero false positives — but blind to re-saved/re-compressed copies.
- **Near duplicates**: 64-bit perceptual hash (pHash) for fast candidate
  generation via a multi-index (pigeonhole-style blocking, avoiding O(n²)
  comparison across the corpus), with every candidate pair confirmed by two
  independent checks — SSIM ≥ 0.78 (structural similarity) and a dark-mask
  IoU ≥ 0.3 (specifically added because pure SSIM is fooled by text-heavy
  document pages where white space dominates the similarity score). Final
  groups are resolved via union-find so transitively-related near-duplicates
  collapse into one group, not fragmented pairs.

### 3.4 Categorization: CLIP zero-shot + OCR boost, not a trained classifier
Zero-shot CLIP similarity against the 7 category prompts (documents,
prescriptions, receipts, people, travel, pets, other) avoids needing a
labeled training set of our own. Tesseract OCR is layered on top
specifically for the document-family categories (documents/receipts/
prescriptions), since CLIP alone confuses text-heavy categories with each
other — OCR keyword evidence (e.g. "subtotal," dosage terms) pushes
borderline cases toward the correct label. This combination measurably
improved document-family accuracy over CLIP alone (92.5% → 98.8% on
documents).

### 3.5 Face clustering: agglomerative over DBSCAN
DBSCAN was tried first and rejected: density-based chaining merged separate
identities into oversized clusters. Average-linkage agglomerative clustering
was more conservative about merges (it merges based on average inter-cluster
distance, not a chain of individually-close points), and was validated
against LFW's known identity labels: ARI 0.987, purity 99.6%, completeness
97.0%, 43 clusters, 0 noise points across 40 real identities. The
merge-distance threshold (0.55) was chosen by sweeping values and picking
the point where false-merges and false-fragmentation were both minimized —
a tighter threshold (0.45) was tested and rejected because it fragmented 18
real identities into multiple clusters, a worse failure mode for a
people-grouping feature than the reverse.

### 3.6 Search: CLIP text-image similarity via FAISS
Natural-language queries are embedded with the same CLIP text encoder used
for categorization prompts, then compared against the same FAISS
`IndexFlatIP` index built from image embeddings — one embedding space serves
both categorization and search, rather than maintaining separate models.

### 3.7 Storage split: Postgres for metadata, filesystem for bytes
Thumbnails are stored as files under `data/processed/thumbs/` (sharded by
hash prefix, so no directory grows unbounded), not as DB blobs. Postgres
holds structured, queryable data — paths, hashes, categories, cluster IDs,
embeddings' index positions — which keeps the database small, fast, and
backup-friendly, and leaves the door open to swapping local disk for cloud
object storage later without touching the schema.

### 3.8 OAuth token storage: Postgres, not file or in-memory
Google OAuth tokens are stored in a single-row `google_token` table rather
than a file (race conditions between the API server and standalone CLI
scripts) or in-memory (lost on every restart, forcing re-auth constantly —
untenable for a live demo). This keeps token access consistent with how
every other piece of shared state in the app already works. Refresh tokens
are stored in plaintext for this project's scope; a production version
would encrypt them at rest.

### 3.9 Heavy compute split: local app, Colab/Kaggle for GPU batch jobs
The FastAPI app, database, and Docker stack run entirely on a local laptop
(RTX 4050, 6GB VRAM). CLIP embedding and face-detection batch jobs — the
only steps with meaningful GPU demand — can optionally run on Colab/Kaggle
GPU instances instead, exporting embeddings/cluster assignments as files
that get pulled back into the local Postgres/FAISS store. This keeps the
core application environment-independent while allowing heavy one-off jobs
to borrow more powerful hardware when needed.

## 4. Verified metrics

| Component | Metric | Result |
|---|---|---|
| Near-duplicate detection | Ground-truth recovery (variants dataset) | 9/9 true variant groups found, 0 cross-identity/cross-document merges |
| Categorization | Document-family accuracy (CLIP+OCR) | ≥95% per category (documents, receipts, prescriptions) |
| CLIP retrieval | Top-20 precision | Receipts 1.00, prescriptions 1.00, documents 0.65 (random baseline ≈ 0.013) |
| Face clustering | Adjusted Rand Index vs. LFW ground truth | 0.987 |
| Face clustering | Cluster purity | 99.6% |
| Face clustering | Completeness | 97.0% |
| Test suite | Pass rate, fresh clone | 19/19 (17 pass + 2 clean skips on empty data) |

## 5. Known limitations

- **Near-duplicate rotation blind spot**: small rotations (~2°) of text-heavy
  document pages can fall just outside the pHash/SSIM/IoU thresholds and go
  undetected — a documented boundary miss, not a silent failure, confirmed
  against ground truth.
- **Face clustering false-merge on low-resolution crops**: a real-world test
  photo (250px crop) merged into an existing cluster of a visually-similar
  identity at a borderline embedding distance (0.543 mean to the cluster vs.
  0.933 to the rest of the corpus, against a 0.55 merge threshold) — a known
  limitation of the InceptionResNetV1 embedding model on low-resolution
  crops of similar-looking individuals, not a clustering-logic bug. The
  threshold was intentionally left as-is, since tightening it fragments
  real identities elsewhere in the corpus (a worse trade-off).
- **Scale demonstrated at ~2,800 images, architected for 100,000+**: the
  design (FAISS indexing, batched processing, sharded thumbnail storage,
  incremental re-scans) targets 100k+ images, but has not been load-tested
  at that scale.
- **Google Photos tested with a small number of real photos** through the
  live OAuth + Picker flow; not stress-tested with large batch imports,
  video handling at volume, or mid-import failure recovery.
- **App is in Google OAuth "Testing" mode**, unverified by Google — expected
  for a project at this stage, but means only explicitly added test-user
  accounts can authorize it, and users will see an "unverified app" warning
  during login.

## 6. Scaling considerations (for 100,000+ images)

- FAISS's `IndexFlatIP` is exact but scales linearly with query cost; at
  100k+ images an approximate index (e.g. `IndexIVFFlat`) would trade a
  small accuracy loss for materially faster search.
- The ingestion scanner already commits in batches and skips already-hashed
  files by default, which keeps re-scans of a large, mostly-unchanged
  library fast.
- Thumbnail sharding by hash prefix keeps any single directory from growing
  past a few hundred files even at 100k+ scale.
- Face clustering (agglomerative, O(n²) memory in its naive form) is the
  component most likely to need revisiting at very large scale — options
  include periodic re-clustering in batches, or switching to an incremental/
  streaming clustering approach that only compares new faces against
  existing cluster centroids rather than the full corpus each time.
