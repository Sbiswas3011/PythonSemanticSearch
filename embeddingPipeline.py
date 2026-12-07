import json
import time
from pathlib import Path
import hashlib
import io
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
import argparse, inspect
import sys
import os
import re
import subprocess
import uuid
from collections import Counter
from functools import partial
from concurrent.futures import ThreadPoolExecutor,as_completed
import psycopg
from dotenv import load_dotenv
from tqdm import tqdm
from pgvector.psycopg import register_vector
import rawpy
from PIL import Image, ImageOps
import pandas as pd
from tabulate import tabulate

import boto3
from botocore.config import Config
from boto3.s3.transfer import TransferConfig

load_dotenv()

MODEL_DIR = r"C:\Users\JAYANTA\Desktop\LLM_Work\models\embeddinggemma2"
JPEG_DIR = Path(r"C:\Users\JAYANTA\Desktop\PythonCases\jpegs_v2")
VECS_FILE = "embeddingsv2.npz"
RECORDS_FILE = "convert_results.jsonl"
DATABASE_URL = os.getenv("DATABASE_URL")
CHUNK = 128
DIM = 768
BATCH = 8
IMG_KWARGS = {"image": {"max_soft_tokens": 1120}}
QUERY = "a flamingo flying alone"
FETCH = "unembedded"  # unembedded, all, custom
NS = uuid.UUID("6f1c0d2e-0000-4000-8000-000000000001")  # never change this once used
EXTENSIONS = ["jpg", "jpeg", "cr2", "cr3"]
IGNORE_DIRS = ["$RECYCLE.BIN", "System Volume Information"]
FIELDS = ["$Directory/$FileName", "$Model", "$SerialNumber", "$ImageUniqueID",
          "$LensSerialNumber", "$SubSecDateTimeOriginal", "$OriginalDocumentID",
          "$DocumentID", "$InstanceID","$DerivedFromDocumentID", "$DerivedFromInstanceID"]

SHARD_DIR = Path("shards")
# SHARD_DIR.mkdir(exist_ok=True)
BUCKET="thumbnail-s3-semanticsearch"
PREFIX="jpegs_v2"

OUT = Path("jpegs_v2")
RESULTS = Path("extract_results.jsonl")

MAX_SIDE = 1600
QUALITY = 90
MIN_NONRAW_SIDE = 512
THUMB_MIN_SIDE = 1200
WORKERS = 4

RETRY_FAILED = False
FRESH_START = False

RAW_EXTS = {".cr2", ".cr3"}
ROT = {3: 180, 5: 90, 6: -90}

Image.MAX_IMAGE_PIXELS = None  # trusted local files

#TODO: pass around a single conn


# SCAN BLOCK
def _normalize_source(source):
    source = source.replace("\\", "/")
    return source if source.endswith("/") else source + "/"

def scan_path(source, out_file="ids.txt", err_file="errors.txt"):
    """Run exiftool over the path. Returns exiftool's exit code."""
    source = _normalize_source(source)
    if not os.path.exists(source):
        raise FileNotFoundError(f"{source} not found, nothing scanned.")

    cmd = ["exiftool", "-r", "-fast"]
    for ext in EXTENSIONS:
        cmd += ["-ext", ext]
    for d in IGNORE_DIRS:
        cmd += ["-i", d]
    cmd += ["-q", "-f", "-p", "|".join(FIELDS), source]

    with open(out_file, "wb") as out, open(err_file, "wb") as err:
        return subprocess.run(cmd, stdout=out, stderr=err).returncode


# STORE BLOCK
def _clean(value):
    """Convert ExifTool's missing-value markers into None."""

    #TODO: check if interchangeable with normalize or combineable
    value = value.strip().strip("*")
    return None if value in ("", "-") else value

def _get_capture_key(image_uid, model, serial, timestamp):
    if image_uid:
        key = f"image:{image_uid}"

    elif model and serial and timestamp:
        key = f"camera:{model}|serial:{serial}|time:{timestamp}"

    else:
        return None

    return uuid.uuid5(uuid.NAMESPACE_URL, key)

def store_scan(source, database_url=DATABASE_URL):

    # TODO: handle the case of repeated scan by getting paths from db and populating a dictionary to avoid reprocessing them
    # TODO: handle parent_capture_key

    if not database_url:
        raise ValueError("Provide --database-url or set DATABASE_URL")

    sql = """
        INSERT INTO files (
            drive_id,
            path,
            filename,
            extension,
            size,
            mtime_ns,
            model,
            serial_number,
            image_unique_id,
            lens_serial_number,
            subsec_datetime_original,
            original_document_id,
            document_id,
            instance_id,
            derivedfrom_docid,
            derivedfrom_instanceid,
            capture_key,
            tracking
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s
        )
        ON CONFLICT (path) DO UPDATE SET
            drive_id = EXCLUDED.drive_id,
            filename = EXCLUDED.filename,
            extension = EXCLUDED.extension,
            size = EXCLUDED.size,
            mtime_ns = EXCLUDED.mtime_ns,
            model = EXCLUDED.model,
            serial_number = EXCLUDED.serial_number,
            image_unique_id = EXCLUDED.image_unique_id,
            lens_serial_number = EXCLUDED.lens_serial_number,
            subsec_datetime_original = EXCLUDED.subsec_datetime_original,
            original_document_id = EXCLUDED.original_document_id,
            document_id = EXCLUDED.document_id,
            instance_id = EXCLUDED.instance_id,
            derivedfrom_docid = EXCLUDED.derivedfrom_docid,
            derivedfrom_instanceid = EXCLUDED.derivedfrom_instanceid,
            capture_key = COALESCE(EXCLUDED.capture_key, files.capture_key),
            tracking = EXCLUDED.tracking,
            status = 'present',
            last_seen = NOW()
    """

    batch = []
    inserted = 0
    skipped = 0
    batch_size = 1000

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            with open(source, "r", encoding="utf-8", errors="replace") as f:

                for line_no, line in enumerate(f, 1):
                    line = line.strip()

                    if not line:
                        continue

                    fields = line.split("|", 10)

                    if len(fields) != 11:
                        print(f"Invalid line {line_no}: expected 11 fields, got {len(fields)}")
                        skipped += 1
                        continue

                    (
                        path,
                        model,
                        serial,
                        image_uid,
                        lens_serial,
                        timestamp,
                        original_document_id,
                        document_id,
                        instance_id,
                        derivedfrom_docid,
                        derivedfrom_instanceid,
                    ) = [_clean(x) for x in fields]

                    try:
                        stat = os.stat(path)
                    except OSError as e:
                        print(f"Cannot stat {path}: {e}")
                        skipped += 1
                        continue

                    filename = os.path.basename(path)
                    filename, ext = os.path.splitext(filename)
                    extension = ext.lower().lstrip(".")

                    drive_id = (
                        os.path.splitdrive(path)[0]
                        .upper()
                        .rstrip(":")
                    )

                    capture_key = _get_capture_key(
                        image_uid,
                        model,
                        serial,
                        timestamp
                    )

                    tracking = capture_key is not None

                    batch.append((
                        drive_id,
                        path,
                        filename,
                        extension,
                        stat.st_size,
                        stat.st_mtime_ns,
                        model,
                        serial,
                        image_uid,
                        lens_serial,
                        timestamp,
                        original_document_id,
                        document_id,
                        instance_id,
                        derivedfrom_docid,
                        derivedfrom_instanceid,
                        capture_key,
                        tracking,
                    ))

                    if len(batch) >= batch_size:
                        cur.executemany(sql, batch)
                        inserted += len(batch)
                        conn.commit()
                        batch.clear()

                        print(f"Stored: {inserted:,}", flush=True)

            if batch:
                cur.executemany(sql, batch)
                inserted += len(batch)
                conn.commit()

    print(
        f"\nScan storage complete."
        f"\nStored: {inserted:,}"
        f"\nSkipped: {skipped:,}",
        flush=True,
    )



# RECONCILIATION BLOCK
def reconcile_parent_child(database_url=DATABASE_URL):

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:

            # 1. Select the largest file for each capture key.
            cur.execute("""
                CREATE TEMP TABLE capture_parents ON COMMIT DROP AS
                SELECT DISTINCT ON (capture_key)
                    capture_key,
                    path AS parent_path
                FROM files
                WHERE capture_key IS NOT NULL
                ORDER BY capture_key, size DESC, path ASC;
            """)

            cur.execute("SELECT COUNT(*) FROM capture_parents")
            parent_count = cur.fetchone()[0]

            # 2. Assign parent references and clear child capture keys.
            cur.execute("""
                UPDATE files AS f
                SET
                    parent_capture_key = CASE
                        WHEN f.path = p.parent_path THEN NULL
                        ELSE p.capture_key
                    END,
                    capture_key = CASE
                        WHEN f.path = p.parent_path THEN p.capture_key
                        ELSE NULL
                    END
                FROM capture_parents AS p
                WHERE f.capture_key = p.capture_key;
            """)

            updated_count = cur.rowcount

            print(f"Parent groups: {parent_count:,}")
            print(f"Records reconciled: {updated_count:,}")

    print("Parent-child reconciliation complete.")

def populate_capture_datetime(database_url=DATABASE_URL):

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:

            cur.execute("SET LOCAL TIME ZONE 'UTC'")

            cur.execute("""
                UPDATE files
                SET capture_datetime =
                    CASE
                        WHEN subsec_datetime_original IS NOT NULL
                             AND subsec_datetime_original <> ''
                        THEN (
                            replace(
                                substring(subsec_datetime_original FROM 1 FOR 10),
                                ':',
                                '-'
                            ) || substring(subsec_datetime_original FROM 11)
                        )::timestamptz

                        WHEN mtime_ns IS NOT NULL
                        THEN to_timestamp(mtime_ns / 1000000000.0)

                        ELSE NULL
                    END
                WHERE capture_datetime IS NULL
            """)

            datetime_updated = cur.rowcount

            print(f"Capture datetimes populated: {datetime_updated:,}")

    print("Capture datetime population complete.")



# DB FETCH BLOCK
SELECT_TEMPLATE = """
SELECT
    id,
    capture_key::text AS capture_key,
    parent_capture_key::text AS parent_capture_key,
    path,
    filename,
    extension,
    size,
    image_unique_id, 
    model, 
    serial_number,
    subsec_datetime_original
FROM files
{extra_where}
ORDER BY id;
"""

def _fetch(database_url, extra_where=""):
    sql = SELECT_TEMPLATE.format(extra_where=extra_where)

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

    return [
        {
            "id": file_id,
            "capture_key": capture_key,
            "parent_capture_key": parent_capture_key,
            "output_id": (
                f"{parent_capture_key}_{file_id}"
                if parent_capture_key is not None
                else str(capture_key)
                if capture_key is not None
                else str(file_id)
            ),
            "src": path,
            "filename": filename,
            "extension": extension,
            "size": size,
            "image_uid": image_uid,
            "model": model,
            "serial": serial,
            "subsec_datetime_original": subsec_datetime_original
        }
        for (
            file_id,
            capture_key,
            parent_capture_key,
            path,
            filename,
            extension,
            size,
            image_uid, 
            model,
            serial,
            subsec_datetime_original
        ) in rows
    ]

def _fetch_unembedded_candidates(database_url):
    """Every individual file where embedding IS NULL."""
    return _fetch(database_url, "WHERE embedding IS NULL")

def _fetch_all_candidates(database_url):
    """Every individual file, regardless of embedding."""
    return _fetch(database_url)

def _fetch_embedding_candidates(database_url):

    sql = """
        SELECT
            f.id,
            f.path,
            f.size,
            f.capture_key,
            f.parent_capture_key
        FROM files f
        WHERE
            (
                -- Parents with children
                (
                    f.capture_key IS NOT NULL
                    AND EXISTS (
                        SELECT 1
                        FROM files c
                        WHERE c.parent_capture_key = f.capture_key
                    )
                )

                -- All children
                OR f.parent_capture_key IS NOT NULL

                -- Unembedded files that belong to a capture group
                OR (
                    f.embedding IS NULL
                    AND (
                        f.capture_key IS NOT NULL
                        OR f.parent_capture_key IS NOT NULL
                    )
                )
            )
        ORDER BY f.id;
    """

    with psycopg.connect(database_url) as conn:
        rows = conn.execute(sql).fetchall()

    manifest = []

    for file_id, path, size, capture_key, parent_capture_key in rows:

        group_key = capture_key or parent_capture_key

        if parent_capture_key is not None:
            output_id = f"{group_key}_{file_id}"
        elif capture_key is not None:
            output_id = str(capture_key)
        else:
            output_id = str(file_id)

        manifest.append({
            "id": file_id,
            "src": path,
            "size": size,
            "capture_key": group_key,
            "parent_capture_key": parent_capture_key,
            "output_id": output_id,
        })

    return manifest


# EXTRACTION BLOCK
class TooSmall(Exception):
    pass

def _safe_name(value):

    value = str(value)
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")

    if cleaned != value or not cleaned:
        cleaned = (cleaned or "x") + "_" + hashlib.sha1(
            value.encode("utf-8")
        ).hexdigest()[:6]

    return cleaned

def _flatten(img):
    if img.mode in ("I;16", "I;16L", "I;16B", "I"):
        arr = np.clip(
            np.asarray(img).astype(np.float32) / 256,
            0,
            255,
        ).astype(np.uint8)
        img = Image.fromarray(arr, "L")

    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        return bg

    return img.convert("RGB")

def _load_raw(path):
    """Return (image, method), where method is 'preview' or 'developed'."""
    with rawpy.imread(path) as raw:
        img = None
        how = "preview"

        try:
            thumb = raw.extract_thumb()

            if thumb.format == rawpy.ThumbFormat.JPEG:
                img = Image.open(io.BytesIO(thumb.data))
                img.load()
                img = img.convert("RGB")
            else:
                img = Image.fromarray(thumb.data)

            if raw.sizes.flip in ROT:
                img = img.rotate(ROT[raw.sizes.flip], expand=True)

            if max(img.size) < THUMB_MIN_SIDE:
                img = None

        except (
            rawpy.LibRawNoThumbnailError,
            rawpy.LibRawUnsupportedThumbnailError,
        ):
            img = None

        if img is None:
            img = Image.fromarray(
                raw.postprocess(
                    half_size=True,
                    use_camera_wb=True,
                )
            )
            how = "developed"

    return img, how

def _load_plain(path):
    with Image.open(path) as im:
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))
        img = _flatten(ImageOps.exif_transpose(im))

    if max(img.size) < MIN_NONRAW_SIDE:
        raise TooSmall(f"{img.size[0]}x{img.size[1]}")

    return img, "plain"

def _convert_one(candidate, out):
    path = candidate["src"]

    output_name = _safe_name(candidate["id"]) + ".jpg"
    output_path = out / output_name

    errors = []

    if not os.path.exists(path):
        errors.append({"path": path, "error": "not found"})
        status = "unavailable"
    else:
        try:
            suffix = Path(path).suffix.lower()

            if suffix in RAW_EXTS:
                img, how = _load_raw(path)
            else:
                img, how = _load_plain(path)

            img.thumbnail((MAX_SIDE, MAX_SIDE))

            tmp_path = output_path.with_name(output_name + ".tmp")
            img.save(tmp_path, format="JPEG", quality=QUALITY)
            tmp_path.replace(output_path)

            return {
                "id": candidate["id"],
                "capture_key": candidate["capture_key"],
                "output_id": candidate["output_id"],
                "status": "ok",
                "jpg": output_name,
                "used": path,
                "how": how,
                "errors": errors,
            }

        except TooSmall as exc:
            status = "too_small"
            errors.append({"path": path, "error": f"too_small: {exc}"})

        except Exception as exc:
            status = "failed"
            errors.append({
                "path": path,
                "error": f"{type(exc).__name__}: {exc}",
            })

    return {
        "id": candidate["id"],
        "capture_key": candidate["capture_key"],
        "output_id": candidate["output_id"],
        "status": status,
        "jpg": None,
        "used": None,
        "errors": errors,
    }

def _load_last_results(results):
    last = {}

    if results.exists():
        with open(results, "r", encoding="utf-8") as log:
            for line in log:
                if line.strip():
                    result = json.loads(line)
                    last[result["id"]] = result

    return last

def _finished(candidate, last, out):
    result = last.get(candidate["id"])

    if result is None:
        return False

    status = result["status"]

    if status == "ok":
        return bool(result.get("jpg")) and (out / result["jpg"]).exists()

    if status == "unavailable" or (status in ("failed", "too_small") and RETRY_FAILED):
        return False

    return True 

def extract_images(database_url=DATABASE_URL,fresh_start=FRESH_START,out=OUT,results=RESULTS,fetch=FETCH):
    if not database_url:
        raise ValueError(
            "Set DATABASE_URL, for example:\n"
            "DATABASE_URL=postgres://user:password@localhost:5432/photo_search"
        )

    out = Path(out)
    results = Path(results)
    out.mkdir(parents=True, exist_ok=True)

    if fresh_start:
        results.write_text("", encoding="utf-8")
        for path in list(out.glob("*.jpg")) + list(out.glob("*.tmp")):
            path.unlink()

    print("Fetching extraction candidates from PostgreSQL...", flush=True)
    if fetch == "unembedded":
        manifest = _fetch_unembedded_candidates(database_url)
    elif fetch == "all":
        manifest = _fetch_all_candidates(database_url)
    print(f"{len(manifest):,} candidate images selected", flush=True)

    last = _load_last_results(results)

    pending = [
        candidate
        for candidate in manifest
        if not _finished(candidate, last, out)
    ]
    pending.sort(key=lambda candidate: candidate["src"].lower())

    print(
        f"{len(pending):,} to extract, "
        f"{len(manifest) - len(pending):,} already done or skipped",
        flush=True,
    )

    counts = {}
    convert = partial(_convert_one, out=out)

    with (
        open(results, "a", encoding="utf-8") as log,
        ThreadPoolExecutor(max_workers=WORKERS) as executor,
        tqdm(total=len(pending), unit="img") as bar,
    ):
        for start in range(0, len(pending), 256):
            chunk = pending[start:start + 256]

            for result in executor.map(convert, chunk):
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()

                last[result["id"]] = result
                counts[result["status"]] = (
                    counts.get(result["status"], 0) + 1
                )
                bar.update(1)

    totals = {}
    for result in last.values():
        totals[result["status"]] = totals.get(result["status"], 0) + 1

    print("This run:", counts or "nothing to do")
    print("Overall:", totals, "->", results)


# EMBEDDING BLOCK
def check_shards(shard_dir=SHARD_DIR, dim=DIM):
    shard_dir = Path(shard_dir)

    if not shard_dir.is_dir():
        raise FileNotFoundError(f"{shard_dir} does not exist")

    checked = 0
    valid = 0
    corrupted = []
    invalid_shape = []
    empty = []
    duplicates = []      # (id, first_shard, later_shard)
    seen = {}            # id -> name of the first shard it appeared in

    shards = sorted(p for p in shard_dir.glob("shard_*.npz") if not p.name.endswith(".tmp.npz"))
    leftovers = sorted(p.name for p in shard_dir.glob("shard_*.tmp.npz"))

    for shard in shards:
        checked += 1

        try:
            with np.load(shard, allow_pickle=False) as data:
                if "ids" not in data or "vectors" not in data:
                    corrupted.append((shard.name, "Missing ids or vectors"))
                    continue

                ids = data["ids"]
                vectors = data["vectors"]

                if ids.ndim != 1:
                    invalid_shape.append((shard.name, f"IDs shape: {ids.shape}"))
                    continue

                if vectors.shape != (len(ids), dim):
                    invalid_shape.append(
                        (shard.name, f"IDs: {len(ids)}, vectors: {vectors.shape}")
                    )
                    continue

                if not np.issubdtype(vectors.dtype, np.number):
                    invalid_shape.append(
                        (shard.name, f"Non-numeric dtype: {vectors.dtype}")
                    )
                    continue

                if not np.isfinite(vectors).all():
                    invalid_shape.append((shard.name, "NaN or infinite values"))
                    continue

                if len(ids) == 0:
                    empty.append(shard.name)
                    continue          # empty is not an error, but not "valid" either

                # Duplicate check: only for shards that passed everything above
                for file_id in ids.tolist():
                    if file_id in seen:
                        duplicates.append((file_id, seen[file_id], shard.name))
                    else:
                        seen[file_id] = shard.name

                valid += 1

        except Exception as e:
            corrupted.append((shard.name, repr(e)))

    print(f"\nChecked: {checked}")
    print(f"Valid: {valid}")
    print(f"Corrupted/unreadable: {len(corrupted)}")
    print(f"Invalid contents/shapes: {len(invalid_shape)}")
    print(f"Empty shards: {len(empty)}")
    print(f"Duplicate ids across shards: {len(duplicates)}")
    print(f"Leftover temp files: {len(leftovers)}")

    if corrupted:
        print("\n--- CORRUPTED / UNREADABLE ---")
        for name, reason in corrupted:
            print(f"{name}: {reason}")

    if invalid_shape:
        print("\n--- INVALID CONTENTS ---")
        for name, reason in invalid_shape:
            print(f"{name}: {reason}")

    if empty:
        print("\n--- EMPTY SHARDS (every image in the chunk failed; see failed.jsonl) ---")
        for name in empty:
            print(name)

    if duplicates:
        print("\n--- DUPLICATE IDS (first 20) ---")
        for file_id, first, later in duplicates[:20]:
            print(f"id {file_id}: in {first} and {later}")
        if len(duplicates) > 20:
            print(f"... and {len(duplicates) - 20} more")

    if leftovers:
        print("\n--- LEFTOVER TEMP FILES (crash leftovers, safe to delete) ---")
        for name in leftovers:
            print(name)

    return {
        "checked": checked,
        "valid": valid,
        "corrupted": corrupted,
        "invalid_shape": invalid_shape,
        "empty": empty,
        "duplicates": duplicates,
        "leftovers": leftovers,
    }

def merge_shards_v2(shard_dir=SHARD_DIR,vecs_file=VECS_FILE,database_url=DATABASE_URL,dim=DIM,to_db=True):
    # 0. Prepare paths
    shard_dir = Path(shard_dir)
    vecs_file = Path(vecs_file)

    if not shard_dir.is_dir():
        raise FileNotFoundError(f"{shard_dir} does not exist, nothing to merge.")

    vecs_file.parent.mkdir(parents=True, exist_ok=True)

    if to_db and not database_url:
        raise ValueError(
            "Provide --database-url or set DATABASE_URL (or use to_db=False)"
        )

    # 1. Collect shards
    shards = sorted(
        p for p in shard_dir.glob("shard_*.npz")
        if not p.name.endswith(".tmp.npz")
    )

    if not shards:
        print("No shards found.")
        return

    # 2. Load existing merged embeddings
    ids, capture_keys, vecs = [], [], []

    if vecs_file.is_file():
        with np.load(vecs_file, allow_pickle=True) as p:
            old_ids = p["ids"].copy()
            # old_capture_keys = p["capture_keys"].copy()
            old_capture_keys = np.asarray([str(k) if k is not None else "" for k in p["capture_keys"]],dtype="<U36")
            old_vecs = p["vectors"].copy()

        if old_vecs.shape != (len(old_ids), dim):
            raise ValueError(
                f"Existing vecs_file has invalid vector shape: {old_vecs.shape}"
            )

        if len(old_capture_keys) != len(old_ids):
            raise ValueError("Existing vecs_file has misaligned capture_keys.")

        if len(old_ids):
            ids.append(old_ids)
            capture_keys.append(old_capture_keys)
            vecs.append(old_vecs.astype(np.float32))

        print(f"Loaded {len(old_ids):,} existing embeddings")

    # 3. Load new shards
    for shard in shards:
        with np.load(shard, allow_pickle=True) as p:
            s_ids = p["ids"].copy()
            # s_capture_keys = p["capture_keys"].copy()
            s_capture_keys = np.asarray([str(k) if k is not None else "" for k in p["capture_keys"]],dtype="<U36")
            s_vecs = p["vectors"].copy()

        if s_vecs.shape != (len(s_ids), dim):
            raise ValueError(
                f"{shard.name}: ids {len(s_ids)}, vectors {s_vecs.shape}, "
                f"expected dim {dim}"
            )

        if len(s_capture_keys) != len(s_ids):
            raise ValueError(
                f"{shard.name}: ids {len(s_ids)}, "
                f"capture_keys {len(s_capture_keys)}"
            )

        if len(s_ids):
            ids.append(s_ids)
            capture_keys.append(s_capture_keys)
            vecs.append(s_vecs.astype(np.float32))

    if not ids:
        print("No embeddings to merge.")
        return

    all_ids = np.concatenate(ids)
    all_capture_keys = np.concatenate(capture_keys)
    all_capture_keys = all_capture_keys.astype("<U36")
    all_vecs = np.concatenate(vecs)

    # 4. Deduplicate by ID, keeping the LAST occurrence
    latest = {}

    for pos, file_id in enumerate(all_ids.tolist()):
        latest[file_id] = pos

    if len(latest) != len(all_ids):
        print(f"Dropped {len(all_ids) - len(latest):,} duplicate IDs")

        keep = sorted(latest.values())

        all_ids = all_ids[keep]
        all_capture_keys = all_capture_keys[keep]
        all_vecs = all_vecs[keep]

    # 5. Normalize vectors
    norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-norm embeddings found.")

    all_vecs /= norms

    # 6. Write merged NPZ atomically
    tmp = vecs_file.with_name(vecs_file.name + ".tmp.npz")

    with open(tmp, "wb") as f:
        np.savez(
            f,
            ids=all_ids,
            capture_keys=all_capture_keys,
            vectors=all_vecs
        )

    tmp.replace(vecs_file)

    print(f"Saved {len(all_ids):,} embeddings to {vecs_file}")

    # 7. Update database
    if not to_db:
        return

    sql = """
        UPDATE files
        SET embedding = %s,
            contrastive_embedding = %s
        WHERE id = %s
    """

    with psycopg.connect(database_url) as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            for start in range(0, len(all_ids), 1000):
                end = min(start + 1000, len(all_ids))

                cur.executemany(
                    sql,
                    [
                        (
                            all_vecs[i],
                            all_vecs[i],
                            int(all_ids[i])
                        )
                        for i in range(start, end)
                    ]
                )

                conn.commit()

                print(f"DB: {end:,}/{len(all_ids):,}", flush=True)

    print("Database updated.")

def generate_embeddings(model_dir=MODEL_DIR,jpeg_dir=JPEG_DIR,database_url=DATABASE_URL,vecs_file=VECS_FILE,chunk_size=CHUNK,batch_size=BATCH,dim=DIM,shard_dir=SHARD_DIR,fetch=FETCH,overwrite=False):

    #TODO: handle case of interrupted failed logs not printing

    # 0. Prepare directories
    jpeg_dir = Path(jpeg_dir)
    shard_dir = Path(shard_dir)
    vecs_file = Path(vecs_file)

    if not jpeg_dir.is_dir():
        raise FileNotFoundError(
            f"{jpeg_dir} does not exist. Run the extract step first."
        )

    shard_dir.mkdir(parents=True, exist_ok=True)
    vecs_file.parent.mkdir(parents=True, exist_ok=True)

    if overwrite:
        # Remove old shards, including leftover .tmp.npz files from crashes
        removed = 0
        for p in shard_dir.glob("shard_*"):
            if p.is_file():
                p.unlink()
                removed += 1

        # Remove old merged output and failure log
        # vecs_file.unlink(missing_ok=True)
        # Path("failed.json").unlink(missing_ok=True)

        print(f"overwrite: removed {removed} old shard files")

    # 1. Load the model
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    model = SentenceTransformer(
        model_dir,
        config_kwargs={"audio_config": None},
        model_kwargs={"torch_dtype": dtype},
    )

    print("device:", model.device, "| dtype:", dtype)

     # 2. Fetch files from DB and match their extracted JPEGs
    candidates = []
    if fetch == "unembedded":
        candidates = _fetch_unembedded_candidates(database_url)
    elif fetch == "all":
        candidates = _fetch_all_candidates(database_url)
    elif fetch == "custom":
        candidates = _fetch_embedding_candidates(database_url)

    records = []

    for candidate in candidates:
        jpg = jpeg_dir / f'{candidate["id"]}.jpg'

        if not jpg.is_file():
            continue

        records.append({
            "id": candidate["id"],
            "capture_key": candidate["capture_key"],
            "jpg": jpg,
            "raw_path": candidate["src"],
        })

    total = len(records)

    if total == 0:

        print("No database files matched with JPEGs. Nothing to embed.")
        return model, records, np.empty((0, dim), dtype=np.float32)

    print(f"{total:,} database files matched with JPEGs")
    print("cuda available:", torch.cuda.is_available())
    print("torch version:", torch.__version__)
    print("model device:", model.device)

    # 3. Generate embeddings in resumable shards
    failed = []
    t0 = time.time()
    done_this_run = 0

    for start in range(0, total, chunk_size):
        shard = shard_dir / f"shard_{start:07d}.npz"

        # Skip shards already generated
        if shard.exists():
            continue

        chunk = records[start:start + chunk_size]

        images, ok_ids, ok_capture_keys = [], [], []

        for r in chunk:
            try:
                with Image.open(r["jpg"]) as im:
                    images.append(im.convert("RGB"))

                ok_ids.append(r["id"])
                ok_capture_keys.append(r["capture_key"])

            except Exception as e:
                failed.append((r["id"], repr(e)))

        if images:
            vecs = model.encode(
                [{"image": im} for im in images],
                batch_size=batch_size,
                truncate_dim=dim,
                normalize_embeddings=True,
                show_progress_bar=False,
                processing_kwargs=IMG_KWARGS,
            ).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        else:
            vecs = np.zeros((0, dim), dtype=np.float32)

        del images

        # Write to a temporary file before replacing the final shard
        tmp = shard.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(ok_ids), capture_keys=np.array(ok_capture_keys), vectors=vecs)
        tmp.replace(shard)

        done_this_run += len(chunk)
        elapsed = time.time() - t0
        rate = done_this_run / elapsed if elapsed > 0 else 0
        remaining = total - (start + len(chunk))

        eta = remaining / rate / 60 if rate > 0 else 0

        print(
            f"{start + len(chunk)}/{total}  "
            f"{1 / rate:.2f} s/img  ETA {eta:.0f} min"
            if rate > 0
            else f"{start + len(chunk)}/{total}",
            flush=True,
        )

    # 4. Save failures
    if failed:
        Path("failed.json").write_text(
            json.dumps(failed, indent=1),
            encoding="utf-8",
        )
        print(len(failed), "images failed, see failed.json")

    # 5. Merge existing shards
    merge_shards_v2(
        shard_dir=shard_dir,
        vecs_file=vecs_file,
        database_url=database_url,
        dim=dim,
        to_db=True
    )

    return model, records, vecs


# SEARCH BLOCK
def _hits_from_file(q, vecs_file, top_k):
    data = np.load(vecs_file, allow_pickle=False)
    ids = data["ids"]
    capture_keys = data["capture_keys"]
    vecs = data["vectors"]

    scores = (vecs @ q) / (
        np.linalg.norm(vecs, axis=1) * np.linalg.norm(q)
    )

    order = scores.argsort()[::-1]
    seen = set()
    hits = []

    for i in order:
        file_id = ids[i].item()
        capture_key = capture_keys[i].item()

        key = capture_key if capture_key else file_id

        if key in seen:
            continue

        seen.add(key)
        hits.append((file_id, float(scores[i])))

        if len(hits) == top_k:
            break

    return hits

def _hits_from_db(q, database_url, top_k):
    sql = """
        SELECT id, capture_key::text, path,
               1 - (embedding <=> %s) AS score
        FROM files
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s
        LIMIT %s
    """

    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        rows = conn.execute(sql, (q, q, top_k * 20)).fetchall()

    seen = set()
    hits = []

    for file_id, capture_key, path, score in rows:
        key = capture_key if capture_key is not None else file_id

        if key in seen:
            continue

        seen.add(key)
        hits.append((file_id, float(score), capture_key, path))

        if len(hits) == top_k:
            break

    return hits

def _lookup(database_url, ids):

    if not ids:
        return {}

    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            """
            SELECT id, capture_key::text, path
            FROM files
            WHERE id = ANY(%s)
            """,
            (list(ids),),
        ).fetchall()

    return {r[0]: (r[1], r[2]) for r in rows}

def test_search(model_dir=MODEL_DIR,jpeg_dir=JPEG_DIR,vecs_file=VECS_FILE,database_url=DATABASE_URL,query=QUERY,mode="both",top_k=5):

    """mode: 'db', 'file', or 'both' (compares the two)."""

    if mode not in ("db", "file", "both"):
        raise ValueError("mode must be 'db', 'file' or 'both'")

    if not database_url:
        raise ValueError("Provide --database-url or set DATABASE_URL")

    jpeg_dir = Path(jpeg_dir)

    if mode in ("file", "both") and not Path(vecs_file).is_file():
        raise FileNotFoundError(
            f"{vecs_file} not found. Run the merge step first."
        )

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    model = SentenceTransformer(
        model_dir,
        config_kwargs={"audio_config": None},
        model_kwargs={"torch_dtype": dtype},
    )

    print("device:", model.device, "| dtype:", dtype)

    q = model.encode(
        query,
        prompt_name="SearchQuery",
        truncate_dim=DIM,
        normalize_embeddings=True,
    ).astype(np.float32)

    q /= np.linalg.norm(q)

    print(f'\nquery: "{query}"')

    results = {}

    if mode in ("db", "both"):
        results["db"] = _hits_from_db(q, database_url, top_k)

    if mode in ("file", "both"):
        raw = _hits_from_file(q, vecs_file, top_k)
        meta = _lookup(database_url, [i for i, _ in raw])

        results["file"] = [
            (i, s, *meta.get(i, (None, None)))
            for i, s in raw
        ]

    for label, hits in results.items():
        print(f"\n--- {label} ---")

        for file_id, score, capture_key, path in hits:
            jpg = jpeg_dir / f"{file_id}.jpg"

            print(
                f"{score:.3f}  id={file_id}  {path}"
                f"{'' if jpg.is_file() else '  [jpg missing]'}"
            )

    if mode == "both":
        db_keys = {
            h[2] if h[2] is not None else h[0]
            for h in results["db"]
        }

        file_keys = {
            h[2] if h[2] is not None else h[0]
            for h in results["file"]
        }

        overlap = len(db_keys & file_keys)
        print(f"\noverlap in top {top_k}: {overlap}/{top_k}")


# UPLOAD BLOCK
def upload_jpegs_to_s3(jpeg_dir=JPEG_DIR,bucket=BUCKET,prefix=PREFIX,region="ap-south-1",workers=16,skip_existing=True,clear_first=False,database_url=DATABASE_URL):

    jpeg_dir = Path(jpeg_dir)

    if not jpeg_dir.is_dir():
        raise FileNotFoundError(f"{jpeg_dir} does not exist")

    if not database_url:
        raise ValueError("Database URL required for upload auditing")

    print("clear first:", clear_first)

    prefix = prefix.strip("/")

    session = boto3.Session(region_name=region)

    s3 = session.client(
        "s3",
        config=Config(
            max_pool_connections=workers + 5,
            retries={"max_attempts": 5, "mode": "adaptive"},
        ),
    )

    transfer_config = TransferConfig(
        multipart_threshold=16 * 1024 * 1024,
        multipart_chunksize=16 * 1024 * 1024,
        max_concurrency=4,
        use_threads=True,
    )

    # 1. Collect JPEGs
    files = [
        p for p in jpeg_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")
    ]

    print(f"Found {len(files):,} JPEGs")

    # 2. Optionally clear the target prefix
    if clear_first:
        if not prefix:
            raise ValueError(
                "Refusing to clear the entire bucket. Specify a prefix."
            )

        print(f"Clearing s3://{bucket}/{prefix}/ ...")

        paginator = s3.get_paginator("list_objects_v2")
        delete_batch = []
        deleted = 0

        with tqdm(desc="Deleting S3 objects", unit="objects") as pbar:
            for page in paginator.paginate(
                Bucket=bucket,
                Prefix=f"{prefix}/",
            ):
                for obj in page.get("Contents", []):
                    delete_batch.append({"Key": obj["Key"]})

                    if len(delete_batch) == 1000:
                        s3.delete_objects(
                            Bucket=bucket,
                            Delete={"Objects": delete_batch, "Quiet": True},
                        )

                        deleted += len(delete_batch)
                        pbar.update(len(delete_batch))
                        delete_batch.clear()

            if delete_batch:
                s3.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": delete_batch, "Quiet": True},
                )

                deleted += len(delete_batch)
                pbar.update(len(delete_batch))

        print(f"Deleted {deleted:,} objects")

    # 3. Discover existing S3 objects
    existing = {}

    if skip_existing and not clear_first:
        print("Fetching existing S3 objects...")

        paginator = s3.get_paginator("list_objects_v2")

        for page in paginator.paginate(
            Bucket=bucket,
            Prefix=f"{prefix}/" if prefix else "",
        ):
            for obj in page.get("Contents", []):
                existing[obj["Key"]] = obj["Size"]

        print(f"Found {len(existing):,} existing objects")

    # 4. Prepare tasks and skipped logs
    tasks = []
    skipped_logs = []

    for path in files:
        key = f"{prefix}/{path.name}" if prefix else path.name
        local_size = path.stat().st_size

        if key in existing and existing[key] == local_size:
            skipped_logs.append((
                key,
                bucket,
                str(path),
                local_size,
                "skipped_existing",
                None,
                int(path.stem)
            ))
            continue

        tasks.append((path, key, local_size))

    print(f"Remaining uploads: {len(tasks):,}")
    print(f"Skipped existing: {len(skipped_logs):,}")

    # 5. Database logging
    log_sql = """
        INSERT INTO s3_upload_audit (
            object_key,
            bucket,
            local_path,
            file_size,
            status,
            error,
            file_id,
            uploaded_at,
            updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s,
                CASE WHEN %s = 'uploaded' THEN NOW() ELSE NULL END,
                NOW())
        ON CONFLICT (object_key)
        DO UPDATE SET
            bucket = EXCLUDED.bucket,
            local_path = EXCLUDED.local_path,
            file_size = EXCLUDED.file_size,
            status = EXCLUDED.status,
            error = EXCLUDED.error,
            file_id = EXCLUDED.file_id,
            uploaded_at = CASE
                WHEN EXCLUDED.status = 'uploaded' THEN NOW()
                ELSE s3_upload_audit.uploaded_at
            END,
            updated_at = NOW()
    """

    def write_logs(cur, logs):
        if not logs:
            return

        cur.executemany(
            log_sql,
            [
                (*record, record[4])
                for record in logs
            ],
        )
        logs.clear()

    uploaded = 0
    failed = []
    start = time.time()

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:

            # Record skipped objects
            write_logs(cur, skipped_logs)
            conn.commit()

            def upload_one(path, key):
                s3.upload_file(
                    str(path),
                    bucket,
                    key,
                    Config=transfer_config,
                    ExtraArgs={"ContentType": "image/jpeg"},
                )
                return path.name

            logs = []

            with ThreadPoolExecutor(max_workers=workers) as executor:

                futures = {
                    executor.submit(upload_one, path, key): (path, key, size)
                    for path, key, size in tasks
                }

                for future in as_completed(futures):
                    path, key, size = futures[future]

                    try:
                        future.result()
                        uploaded += 1
                        status = "uploaded"
                        error = None

                    except Exception as e:
                        error = repr(e)
                        failed.append({
                            "file": str(path),
                            "key": key,
                            "error": error,
                        })
                        status = "failed"

                    logs.append((
                        key,
                        bucket,
                        str(path),
                        size,
                        status,
                        error,
                        int(path.stem)
                    ))

                    completed = uploaded + len(failed)

                    if len(logs) >= 100:
                        write_logs(cur, logs)
                        conn.commit()

                    if completed % 100 == 0 or completed == len(tasks):
                        elapsed = time.time() - start
                        rate = completed / elapsed if elapsed else 0
                        remaining = len(tasks) - completed
                        eta = remaining / rate / 60 if rate else 0

                        print(
                            f"{completed:,}/{len(tasks):,} | "
                            f"uploaded {uploaded:,} | "
                            f"failed {len(failed):,} | "
                            f"{rate:.1f} files/s | ETA {eta:.1f} min",
                            flush=True,
                        )

            # Flush remaining logs
            write_logs(cur, logs)
            conn.commit()

    # 6. Final report
    print("\nUpload complete")
    print(f"Uploaded: {uploaded:,}")
    print(f"Skipped: {len(skipped_logs):,}")
    print(f"Failed: {len(failed):,}")

    return {
        "uploaded": uploaded,
        "skipped": len(skipped_logs),
        "failed": failed,
    }


#HELATH BLOCK
def show_pipeline_health(database_url=DATABASE_URL):
    sql = """
    WITH s3 AS (
        SELECT
            file_id,
            BOOL_OR(status = 'uploaded') AS uploaded
        FROM s3_upload_audit
        WHERE file_id IS NOT NULL
        GROUP BY file_id
    )
    SELECT
        UPPER(SUBSTRING(f.path FROM '^([A-Za-z]):')) AS drive,
        COUNT(DISTINCT f.id) AS total_files,

        COUNT(DISTINCT e.file_id) AS extraction_audited,
        COUNT(DISTINCT e.file_id) FILTER (
            WHERE e.extraction_status = 'failed'
        ) AS extraction_failed,
        COUNT(DISTINCT e.file_id) FILTER (
            WHERE e.extraction_status = 'no_log'
        ) AS extraction_no_log,
        COUNT(DISTINCT e.file_id) FILTER (
            WHERE e.extraction_status = 'too_small'
        ) AS extraction_too_small,

        COUNT(DISTINCT f.id) FILTER (
            WHERE s3.uploaded
        ) AS s3_uploaded,
        COUNT(DISTINCT f.id) FILTER (
            WHERE s3.file_id IS NULL
        ) AS s3_not_audited,
        COUNT(DISTINCT f.id) FILTER (
            WHERE s3.file_id IS NOT NULL AND NOT s3.uploaded
        ) AS s3_not_uploaded

    FROM files f
    LEFT JOIN extraction_audit e ON e.file_id = f.id
    LEFT JOIN s3 ON s3.file_id = f.id
    GROUP BY drive
    ORDER BY drive;
    """

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]

    print("\nPIPELINE HEALTH")
    print("=" * 174)
    print(tabulate(
        rows,
        headers=columns,
        tablefmt="rounded_outline",
        intfmt=",",
        numalign="right"
    ))
    print("=" * 174)

    return rows

def audit_extraction(database_url=DATABASE_URL, fetch=FETCH, out=OUT, results=RESULTS, batch_size=1000):

    out = Path(out)
    results = Path(results)

    if fetch == "unembedded":
        manifest = _fetch_unembedded_candidates(database_url)
    elif fetch == "all":
        manifest = _fetch_all_candidates(database_url)
    else:
        raise ValueError(fetch)

    last = _load_last_results(results)

    missing = 0
    status_counts = {}
    audited_ids = []

    sql = """
        INSERT INTO extraction_audit (
            file_id,
            expected_jpeg,
            extraction_status,
            extraction_errors,
            capture_key_status,
            audited_at
        )
        VALUES (%s, %s, %s, %s, %s, NOW())
        ON CONFLICT (file_id)
        DO UPDATE SET
            expected_jpeg = EXCLUDED.expected_jpeg,
            extraction_status = EXCLUDED.extraction_status,
            extraction_errors = EXCLUDED.extraction_errors,
            capture_key_status = EXCLUDED.capture_key_status,
            audited_at = NOW()
    """

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            batch = []

            for candidate in manifest:
                id = candidate["id"]
                jpg = out / f"{id}.jpg"

                if jpg.is_file():
                    continue

                entry = last.get(id)
                extraction_status = (
                    entry.get("status") if entry else "no_log"
                )

                capture_key = _get_capture_key(
                    candidate["image_uid"],
                    candidate["model"],
                    candidate["serial"],
                    candidate["subsec_datetime_original"]
                )

                key_status = (
                    "capture_key_formable"
                    if capture_key is not None
                    else "capture_key_unformable"
                )

                status_counts[extraction_status] = (
                    status_counts.get(extraction_status, 0) + 1
                )
                status_counts[key_status] = (
                    status_counts.get(key_status, 0) + 1
                )

                batch.append((
                    candidate["id"],
                    str(jpg),
                    extraction_status,
                    json.dumps(
                        entry.get("errors", []) if entry else [],
                        ensure_ascii=False
                    ),
                    key_status
                ))

                audited_ids.append(candidate["id"])
                missing += 1

                if len(batch) >= batch_size:
                    cur.executemany(sql, batch)
                    batch.clear()
                    print(f"Audited {missing:,}", flush=True)

            if batch:
                cur.executemany(sql, batch)

            # Remove stale audit records for this candidate set.
            if fetch == "all":
                cur.execute("""
                    DELETE FROM extraction_audit
                    WHERE file_id IN (
                        SELECT id FROM files
                    )
                    AND file_id <> ALL(%s)
                """, (audited_ids,))

            elif fetch == "unembedded":
                # Only clean records belonging to the current manifest.
                cur.execute("""
                    DELETE FROM extraction_audit
                    WHERE file_id = ANY(%s)
                    AND file_id <> ALL(%s)
                """, (
                    [candidate["id"] for candidate in manifest],
                    audited_ids
                ))

            removed = cur.rowcount

    print(f"\nTotal candidates: {len(manifest):,}")
    print(f"Missing JPEGs: {missing:,}")
    print(f"Stale audit records removed: {removed:,}")

    print("\nStatus breakdown:")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count:,}")

    print("\nAudit results saved to extraction_audit.")

    return missing

# CLI BLOCK
def do_nothing(*args, **kwargs):
    print("Doing nothing. Use --all or specify a step to run.")



def _parse_bool(value):
    if isinstance(value, bool):
        return value

    value = value.lower()

    if value in ("true", "1", "yes", "y"):
        return True

    if value in ("false", "0", "no", "n"):
        return False

    raise argparse.ArgumentTypeError(
        f"Invalid boolean value: {value}"
    )
# order here = order they run in
STEPS = {
    "scan": scan_path,
    "store": store_scan,
    "extract": extract_images,
    "reconcile": reconcile_parent_child,
    "set_time": populate_capture_datetime,
    "gen": generate_embeddings,
    "test": test_search,
    "upload": upload_jpegs_to_s3,
    "audit": audit_extraction,
    "health": show_pipeline_health,

    "do_nothing": do_nothing,
    "check": check_shards,
    "merge": merge_shards_v2,
}

def main(argv=None):
    p = argparse.ArgumentParser(description="Photo pipeline")
    for name in STEPS:
        p.add_argument(f"--{name}", action="store_true", help=f"run the {name} step")
    p.add_argument("--all", action="store_true", help="run every step in order")

    # one flag per distinct parameter name across all steps
    seen = {}
    for fn in STEPS.values():
        for pname, param in inspect.signature(fn).parameters.items():
            if pname in seen:
                continue
            seen[pname] = param
            p.add_argument(
                f"--{pname.replace('_', '-')}",
                dest=pname,
                type=(
                    _parse_bool if isinstance(param.default, bool)
                    else type(param.default)
                    if param.default is not inspect.Parameter.empty
                    and param.default is not None
                    else str
                ),
                default=None,                      # None = "not given", function default applies
                help=f"(default: {param.default})",
            )

    args = p.parse_args(argv)
    selected = [n for n in STEPS if args.all or getattr(args, n)]
    if not selected:
        p.print_help()
        return 1

    for name in selected:
        print(f"\n=== performing {name} ===", flush=True)
        params = inspect.signature(STEPS[name]).parameters
        kwargs = {k: v for k, v in vars(args).items() if k in params and v is not None}
        STEPS[name](**kwargs)
        print(f"\n=== {name} completed ===", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())

# TODO: handle cases of capture key null in F drive, lot of jpgs no raw files exist
# TODO: handle cases of multiple files sharing same capture key, only keep one with max size, others add refernce of parent id, do only after a complete clean run
# TODO: handle cases of duplicate capture key made with erroneus data
#case e94945d8-7891-5b6f-9833-a50f67171127, 8fd8d12a-0445-59bf-b14a-e4fa1c8c29a1, cc319a4d-f8a0-5548-aa39-450bb0864b77, 046ac46c-d7bf-50f5-89fe-c859ff616eb5, 40a6fc3a-f523-503e-bafc-8268786039fc: same image uniqueid for a bunch of phone
#case 13fd6149-1a23-55ad-bf08-82cc36f4d251, 5cbeff68-9af1-519a-b0d8-85596d4b09af, f4e81749-d5f6-5c3b-ae97-3a5af61615ce, bc093cdd-cce8-59ab-81c0-da390ae95873: same model and serial and subsectime for a bunch of random files