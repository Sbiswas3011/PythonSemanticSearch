## Overview

Photo search system: text and image queries over an embedded photo library, with a
Flask API and a React web app.

## Components

### Ingestion pipeline (`pipeline.py`)

Scans drives for photos, stores their metadata in Postgres, extracts JPEG previews,
embeds them and uploads the previews to S3. Each step is a CLI flag, and steps run
in the order below when you pass `--all`.

| Step | What it does |
|---|---|
| `--scan` | Runs `exiftool -r -fast` over a folder (`jpg`, `jpeg`, `cr2`, `cr3`; skips `$RECYCLE.BIN` and `System Volume Information`). Writes `ids.txt` and `errors.txt`. |
| `--store` | Reads `ids.txt` and upserts rows into `files` (conflict key: `path`). Sets `status='present'`, `last_seen`, and `tracking`. |
| `--extract` | Converts each file to a JPEG named `<file id>.jpg` (max side 1600, quality 90). RAW files use the embedded preview if it is at least 1200px, otherwise they are developed at half size. Non-RAW files under 512px are skipped. Resumable via `extract_results.jsonl`. |
| `--reconcile` | Groups files by `capture_key`. The largest file becomes the parent; the others get `parent_capture_key` and their own `capture_key` is cleared. |
| `--set_time` | Fills `capture_datetime` from `SubSecDateTimeOriginal`, falling back to file mtime. |
| `--gen` | Embeds the JPEGs in resumable shards (128 images per shard, batch 8, 768-dim, normalized), then merges them. |
| `--merge` | Merges shards into `embeddingsv2.npz` (keeps the last copy of duplicate ids, L2-normalizes) and writes vectors to the DB. |
| `--check` | Validates shards (shape, NaN, duplicates, leftover temp files). |
| `--test` | Runs a text query against the DB and the `.npz` file and compares the top-k overlap. |
| `--upload` | Uploads JPEGs to S3 (16 threads, skips objects already there with the same size) and records each one in `s3_upload_audit`. |
| `--audit` | Records missing JPEGs and why in `extraction_audit`. |
| `--health` | Prints a per-drive table of extraction and S3 upload counts. |

**Metadata kept per file:** path, drive id, extension, size, mtime, camera model,
serial number, ImageUniqueID, lens serial, `SubSecDateTimeOriginal`, and the XMP
document and instance ids.

**Capture key:** a UUIDv5 built from `ImageUniqueID`, or from `model|serial|timestamp`
when that is missing. It groups a RAW file with its JPEG copies. `tracking` is true
when a capture key could be formed.

**Embeddings:** a SentenceTransformer model loaded from `MODEL_DIR`, with image and
text sharing one space (text queries use the `SearchQuery` prompt). Vectors are
stored in Postgres with pgvector and searched by cosine distance.

**Requirements:** `exiftool` on PATH, Postgres with pgvector, a `DATABASE_URL` in `.env`,
AWS credentials for S3, and the Python packages imported at the top of the file.
`MODEL_DIR`, `JPEG_DIR`, `BUCKET` and `PREFIX` are constants at the top of the file.

**Usage:**
    python pipeline.py --scan --source D:/Photos
    python pipeline.py --store --source ids.txt
    python pipeline.py --extract --reconcile --set_time --gen --upload
    python pipeline.py --health

Any function parameter is also a flag (`--fetch all`, `--dim 768`,
`--database-url ...`).

### Backend server (Flask + Postgres)
Embeds the query, runs a vector search with filters, and logs every search.

| Endpoint | Description |
|---|---|
| `GET/POST /search` | Search by text (`q`), by image upload (`image`), or by cached `search_id`. Params: `offset`, `dim` (index 0-3), `filters` (JSON), optional `capture_key`. |
| `GET /search-logs/latest` | Most recent log entry. |
| `GET /search-logs/recent?limit=N` | Last N log entries (1-100, default 10). |
| `GET /health` | Health check used by the frontend. |

Notes:
- Embedding sizes are selectable: 768 / 512 / 256 / 128 (`dim` is the index into `EMBED_DIMS`).
- The query vector is cached by `search_id`, so "load more" and re-runs skip re-encoding.
  An expired id returns 404 "Search expired".
- Filters: `limit`, `drive_id`, `extension`, `model`, `serial_number`, `status`,
  `tracking`, `capture_datetime` (any / before / after / on / between).
- Each search is written to `search_logs` and returned in the response as `log`
  (same shape as `/search-logs/latest`). It is `null` when `capture_key` is set.
- Responses include `app_timings`, `search_timings` and `query_timings`.

Setup and env vars: TODO

### Frontend web app (React + Vite)
- Text search, image upload, and live camera capture with quality selection.
- Embedding dimension selector and a settings panel with all filters.
- Recent searches (last 3) with thumbnails. Clicking a selected entry again re-runs
  it with its saved filters; the log JSON is shown below.
- Lightbox with a correction form, and a placeholder when an image is unavailable.
- Polls the API; if unreachable, shows a prompt to accept the server's HTTPS certificate.

Config: `VITE_API_BASE` = API base URL.
Run: TODO

## Roadmap (pending)
- [ ] Docker build
- [ ] MCP server
- [ ] Face detection
- [ ] Bird detection (YOLO)
- [ ] Contrastive embedding: the `contrastive_embedding` column exists, but `merge`
      currently writes the same vector to both `embedding` and `contrastive_embedding`.