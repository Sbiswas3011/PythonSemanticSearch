from datetime import datetime, timezone
import os
import re
import uuid
import threading
from pathlib import Path
from collections import OrderedDict
import time
import json

import numpy as np
import hashlib
import torch
import torch.nn.functional as F

from flask import Flask, request, jsonify, redirect, abort
from flask_cors import CORS
from flask import send_from_directory

from PIL import Image
from sentence_transformers import SentenceTransformer
from pgvector.psycopg import register_vector

import boto3
from botocore.exceptions import ClientError

from psycopg_pool import ConnectionPool
from psycopg.types.json import Json
from psycopg.rows import dict_row

BASE = Path(__file__).parent

if os.name == "nt":
    MODEL_DIR = r"C:\Users\JAYANTA\Desktop\LLM_Work\models\embeddinggemma2"
else:
    MODEL_DIR = "/opt/semantic-search/model/embeddinggemma2"

EMB_FILE = BASE / "embeddingsv2.npz"

DATABASE_URL = os.environ["DATABASE_URL"]

DIM = 768
EMBED_DIMS = (768, 512, 256, 128)

PAGE = 24
USE_FILTERS_CACHE = True
_filters_cache = None

IMG_KWARGS = {"image": {"max_soft_tokens": 1120}}

S3_BUCKET = os.environ.get(
    "S3_BUCKET", "thumbnail-s3-semanticsearch"
)
S3_PREFIX = os.environ.get("S3_PREFIX", "jpegs_v2").strip("/")
AWS_REGION = os.environ.get("AWS_DEFAULT_REGION", "ap-south-1")

JPEG_DIR = r"C:\Users\JAYANTA\Desktop\PythonCases\jpegs_v2"

FILTER_COLUMNS = {"drive_id", "extension", "model", "serial_number", "status", "tracking"}

CACHE_MAX = 100
_embedding_count = None

app = Flask(__name__)
app.json.sort_keys = False
CORS(app, resources={
    r"/*": {
        "origins": [
            "https://sbiswas3011.github.io",
            "http://localhost:5173",
            "http://192.168.29.220:5173",
            "https://initiatives-command-deals-spaces.trycloudflare.com"
        ]
    }
})

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = SentenceTransformer(
    MODEL_DIR,
    device="cuda" if torch.cuda.is_available() else "cpu",
    config_kwargs={"audio_config": None},
)

s3 = boto3.client("s3", region_name=AWS_REGION)

# Model access and correction updates
model_lock = threading.Lock()
db_lock = threading.Lock()

# Cache query vectors, not complete search results.
query_cache = OrderedDict()
image_cache = OrderedDict()
search_cache = OrderedDict()

pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=2,
    max_size=10,
    kwargs={
        "autocommit": False,
    },
    configure=register_vector,
    open=True,
)

def get_connection():
    return pool.connection()

def db_health(prewarm=False):
    indexes = [
        "idx_files_embedding_halfvec_hnsw",
        "idx_files_embedding_halfvec_512_hnsw",
        "idx_files_embedding_halfvec_256_hnsw",
        "idx_files_embedding_halfvec_128_hnsw",
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:

            # 1. Check database connectivity
            cur.execute("SELECT 1")
            if cur.fetchone()[0] != 1:
                return False

            result = {
                "healthy": True,
            }

            if prewarm:
                result["prewarm"] = {}

                for index in indexes:
                    cur.execute("""
                        SELECT pg_prewarm(%s::regclass, 'buffer')
                    """, (index,))

                    result["prewarm"][index] = cur.fetchone()[0]

                    # Check buffer residency
                    cur.execute("""
                        SELECT
                            COUNT(*) AS cached_pages,
                            ROUND(
                                COUNT(*) * 100.0 /
                                NULLIF(
                                    pg_relation_size(%s::regclass) / 8192,
                                    0
                                ),
                                2
                            ) AS cached_percent
                        FROM pg_buffercache
                        WHERE relfilenode = pg_relation_filenode(
                            %s::regclass
                        )
                    """, (index, index))

                    cached_pages, cached_percent = cur.fetchone()

                    result["prewarm"][index] = {
                        "prewarmed_pages": result["prewarm"][index],
                        "cached_pages": cached_pages,
                        "cached_percent": cached_percent
                    }

            print("[DB HEALTH]", result, flush=True)

            return result

def get_embedding_count(conn):
    global _embedding_count

    if _embedding_count is None:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*)
                FROM files
                WHERE contrastive_embedding IS NOT NULL
            """)
            _embedding_count = cur.fetchone()[0]

    return _embedding_count

def fetch_embedding(file_id):
    """Fetch the current contrastive embedding and capture key."""

    sql = """
        SELECT id, capture_key, contrastive_embedding
        FROM files
        WHERE id = %s
        LIMIT 1
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (file_id,))
            return cur.fetchone()

def update_embedding(file_id, capture_key, vector):
    """
    Update the selected image.

    If capture_key exists, update all sibling files.
    Otherwise update only the selected row.
    """

    with get_connection() as conn:
        with conn.cursor() as cur:

            if capture_key:
                cur.execute(
                    """
                    UPDATE files
                    SET contrastive_embedding = %s
                    WHERE capture_key = %s
                    """,
                    (vector, capture_key),
                )
            else:
                cur.execute(
                    """
                    UPDATE files
                    SET contrastive_embedding = %s
                    WHERE id = %s
                    """,
                    (vector, file_id),
                )

        conn.commit()

def parse_query(q):
    """Parse expressions such as: birds + outdoors - cage."""

    parts = re.split(r"\s+([+-])\s+", q.strip()) if q.strip() else []

    terms = []
    sign = 1

    for part in parts:
        part = part.strip()

        if not part:
            continue
        elif part == "+":
            sign = 1
        elif part == "-":
            sign = -1
        else:
            terms.append((part, sign))

    return terms

def encode_query(q="", image=None, dim=0):
    """Create one normalized query vector."""

    timing_title = "ENCODE TIMING"  # edit this to change the printed label

    timings = {}
    last = time.perf_counter()
    start = last

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now

    if not 0 <= dim < len(EMBED_DIMS):
        raise ValueError("Invalid embedding dimension.")

    target_dim = EMBED_DIMS[dim]
    terms = parse_query(q)

    if image is None and not any(sign > 0 for _, sign in terms):
        raise ValueError("Query requires an image or positive text term.")

    qv = np.zeros(target_dim, dtype=np.float32)

    mark("setup")

    with model_lock:
        mark("lock_wait")

        # Image query
        if image is not None:
            vector = model.encode(
                {"image": image},
                truncate_dim=target_dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
                processing_kwargs=IMG_KWARGS,
            )

            qv += np.asarray(vector, dtype=np.float32).reshape(-1)

            mark("image_encode")

        # Text query
        if terms:
            texts = [text for text, _ in terms]

            vectors = model.encode(
                texts,
                prompt_name="SearchQuery",
                truncate_dim=target_dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

            for (_, sign), vector in zip(terms, vectors):
                qv += sign * vector

            mark("text_encode")

    norm = np.linalg.norm(qv)

    if norm < 1e-8:
        raise ValueError("Query vectors cancel out.")

    result = (qv / norm).astype(np.float32)

    mark("normalize")

    timings["total"] = round((time.perf_counter() - start) * 1000, 2)

    print(
        f"[{timing_title}] "
        + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
        flush=True,
    )

    return result, timings

def search_npz(query_vector, dim=0, offset=0, limit=PAGE):
    """
    Exact cosine similarity search against NPZ embeddings.
    """

    timing_title = "NPZ SEARCH TIMING"  # edit this to change the printed label

    timings = {}
    last = time.perf_counter()
    start = last

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now

    data = np.load(EMB_FILE, allow_pickle=False)

    ids = data["ids"]
    capture_keys = data["capture_keys"]
    vectors = data["vectors"]

    mark("load")

    target_dim = EMBED_DIMS[dim]
    vectors = vectors[:, :target_dim]
    query_vector = query_vector[:target_dim]

    mark("slice")

    scores = (
        vectors @ query_vector
    ) / (
        np.linalg.norm(vectors, axis=1) *
        np.linalg.norm(query_vector)
    )

    mark("scoring")

    total = len(scores)

    order = np.argsort(scores)[::-1][offset:offset + limit]

    mark("sort")

    results = [
        {
            "id": str(ids[i].item()),
            "capture_key": capture_keys[i].item(),
            "score": round(float(scores[i]), 4),
            "raw_path": None,
        }
        for i in order
    ]

    mark("format")

    timings["total"] = round((time.perf_counter() - start) * 1000, 2)

    print(
        f"[{timing_title}] "
        + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
        flush=True,
    )

    return total, results, timings

def search_db(query_vector, dim=0, offset=0, limit=PAGE, source="db", capture_key=None, explain=False, filters=None):
    """
    Search PostgreSQL or NPZ using cosine similarity.
    """

    if source == "npz":
        return search_npz(query_vector, dim, offset, limit)

    if source != "db":
        raise ValueError("source must be 'db' or 'npz'")

    timing_title = "SEARCH TIMING"  # edit this to change the printed label

    timings = {}
    last = time.perf_counter()
    start = last

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now

    if capture_key is not None:
        sql = """
            SELECT
                id,
                capture_key,
                parent_capture_key,
                path,
                tracking
            FROM files
            WHERE capture_key = %s
            LIMIT 2
        """

        mark("sql_build")

        with get_connection() as conn:
            mark("connection")

            with conn.cursor() as cur:
                cur.execute(sql, (capture_key,))
                mark("query_execute")

                rows = cur.fetchall()
                mark("fetch")

        if len(rows) > 1:
            raise ValueError(f"Duplicate capture_key found: {capture_key}")

        results = [
            {
                "id": str(file_id),
                "capture_key": row_capture_key,
                "score": None,
                "raw_path": path,
                "parent_capture_key": parent_capture_key,
                "tracking": tracking,
            }
            for file_id, row_capture_key, parent_capture_key, path, tracking in rows
        ]

        total = len(rows)
        mark("format")

        timings["total"] = round((time.perf_counter() - start) * 1000, 2)

        print(
            f"[{timing_title} - CAPTURE KEY] "
            + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
            flush=True,
        )

        return total, results, timings

    target_dim = EMBED_DIMS[dim]

    if target_dim == DIM:
        expression = "contrastive_embedding::halfvec(768)"
    else:
        expression = (
            f"subvector(contrastive_embedding, 1, {target_dim})"
            f"::halfvec({target_dim})"
        )

    # Build the filter clauses (column names come from the whitelist only)
    conditions = []
    filter_params = []

    if filters is None:
        filters = {}

    for key, value in filters.items():
        if isinstance(value, list):
            if "All" in value:
                continue
            if not value:
                continue

        elif value == "All" or value is None or value == "":
            continue

        if key == "capture_datetime":

            condition = value.get("condition")

            if condition == "any":
                continue

            elif condition == "before":
                conditions.append(
                    "capture_datetime < (%s::date AT TIME ZONE 'UTC')"
                )
                filter_params.append(value.get("date"))

            elif condition == "after":
                conditions.append(
                    "capture_datetime >= ((%s::date + 1) AT TIME ZONE 'UTC')"
                )
                filter_params.append(value.get("date"))

            elif condition == "on":
                conditions.append("""
                    capture_datetime >= (%s::date AT TIME ZONE 'UTC')
                    AND capture_datetime < ((%s::date + 1) AT TIME ZONE 'UTC')
                """)
                filter_params.extend([value.get("date"),value.get("date")])

            elif condition == "between":
                conditions.append("""
                    capture_datetime >= (%s::date AT TIME ZONE 'UTC')
                    AND capture_datetime < ((%s::date + 1) AT TIME ZONE 'UTC')
                """)
                filter_params.extend([
                    value.get("startDate"),
                    value.get("endDate")
                ])

            else:
                raise ValueError(f"Unknown date condition: {condition}")

        elif key in FILTER_COLUMNS:

            if key == "tracking":
                value = [v.lower() == "true" for v in value] if isinstance(value, list) else value.lower() == "true"

            if isinstance(value, list):
                conditions.append(f"{key} = ANY(%s)")
            else:
                conditions.append(f"{key} = %s")
            filter_params.append(value)

        else:
            raise ValueError(f"Unknown filter: {key}")

    where_extra = "".join(f" AND {c}" for c in conditions)

    # print(where_extra, filter_params, flush=True)

    sql = f"""
        SELECT
            id,
            capture_key,
            parent_capture_key,  
            path,
            tracking,
            1 - ({expression} <=> %s::halfvec({target_dim})) AS score
        FROM files
        WHERE contrastive_embedding IS NOT NULL {where_extra}
        ORDER BY {expression} <=> %s::halfvec({target_dim})
        LIMIT %s OFFSET %s
    """

    # Order must match the %s order in the SQL above
    # params = [query_vector, *filter_params, query_vector, limit, offset]

    mark("sql_build")

    with get_connection() as conn:
        mark("connection")

        with conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.ef_search = 100")
            cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            mark("hnsw_setup")

            total = get_embedding_count(conn)
            mark("count")

            if explain:
                cur.execute(
                    "EXPLAIN (ANALYZE, BUFFERS) " + sql,
                    (query_vector, *filter_params, query_vector, limit, offset),
                )
                plan = "\n".join(row[0] for row in cur.fetchall())
                print("[EXPLAIN]\n" + plan, flush=True)
                last = time.perf_counter()  # don't count explain time in the next mark

            cur.execute(sql, (query_vector, *filter_params, query_vector, limit, offset))
            mark("query_execute")

            # debug only: build the final query string
            # with psycopg.ClientCursor(conn) as dbg:
            #     print(f"SQL Query: {dbg.mogrify(sql, (query_vector, *filter_params, query_vector, limit, offset))}", flush=True)

            rows = cur.fetchall()
            mark("fetch")

    results = [
        {
            "id": str(file_id),
            "capture_key": capture_key,
            "score": round(float(score), 4),
            "raw_path": path,
            "parent_capture_key": parent_capture_key,
            "tracking": tracking
        }
        for file_id, capture_key, parent_capture_key, path, tracking, score in rows
    ]

    mark("format")

    timings["total"] = round((time.perf_counter() - start) * 1000, 2)

    print(
        f"[{timing_title}] "
        + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
        flush=True,
    )

    return total, results, timings

def cache_query(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)

    while len(cache) > CACHE_MAX:
        cache.popitem(last=False)

def get_cached_query(cache, key):
    if key not in cache:
        return None

    cache.move_to_end(key)
    return cache[key]

def contrastive_update(image_vector, wrong_text_vector, correct_text_vector, margin=0.15, preserve_weight=2.0, lr=0.01, steps=100):
    """Optimize one image embedding."""

    original = F.normalize(
        torch.as_tensor(image_vector, dtype=torch.float32),
        dim=0,
    ).detach()

    wrong = F.normalize(
        torch.as_tensor(wrong_text_vector, dtype=torch.float32),
        dim=0,
    ).detach()

    correct = F.normalize(
        torch.as_tensor(correct_text_vector, dtype=torch.float32),
        dim=0,
    ).detach()

    updated = torch.nn.Parameter(original.clone())
    optimizer = torch.optim.Adam([updated], lr=lr)

    for _ in range(steps):
        optimizer.zero_grad()

        v = F.normalize(updated, dim=0)

        sim_wrong = torch.dot(v, wrong)
        sim_correct = torch.dot(v, correct)

        ranking_loss = F.relu(
            margin + sim_wrong - sim_correct
        )

        preservation_loss = 1 - torch.dot(v, original)

        loss = ranking_loss + preserve_weight * preservation_loss

        loss.backward()
        optimizer.step()

    return F.normalize(updated.detach(), dim=0).cpu().numpy()

def log_hit(status, q, filters, timings, search_type, first_image_id=None, confidence=None, summary=None, dim=0):
    log_id = uuid.uuid4()
    created_at = datetime.now(timezone.utc)
    summary = summary or {}

    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO search_logs
                    (id, endpoint, method, type, status, query, filters, timings,
                     first_image_id, confidence, response, dimension, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    log_id, "/search", request.method, search_type, status, q,
                    Json(filters), Json(timings), first_image_id, confidence,
                    Json(summary), dim, created_at,
                ),
            )
    except Exception:
        app.logger.exception("Failed to write search log")

    return {
        "id": str(log_id),
        "dimension": dim,
        "endpoint": "/search",
        "method": request.method,
        "type": search_type,
        "status": status,
        "query": q,
        "filters": filters,
        "timings": timings,
        "first_image_id": first_image_id,
        "confidence": confidence,
        "response": summary,
        "created_at": created_at.isoformat(),
    }

def fetch_logs(limit, offset=0):
    with get_connection() as conn:
        cur = conn.execute(
            "SELECT id::text, dimension, endpoint, method, type, status, query, filters, timings, "
            "first_image_id, confidence, response, created_at "
            "FROM search_logs ORDER BY created_at DESC LIMIT %s OFFSET %s",
            (limit, offset),
        )
        cols = [c.name for c in cur.description]
        return [
            {**dict(zip(cols, row)), "created_at": row[cols.index("created_at")].isoformat()}
            for row in cur.fetchall()
        ]

@app.route("/health")
def health():
    try:
        return jsonify(
            status="ok",
            # database=db_health(),
        )
    except Exception:
        app.logger.exception("Health check failed")
        return jsonify(status="error"), 503

@app.route("/filters")
def getfilters():
    global _filters_cache

    timings = {}
    last = time.perf_counter()
    start = last

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now

    # Flag: ?use_cache=false skips the cache and refreshes it
    use_cache = request.args.get("use_cache", str(USE_FILTERS_CACHE)).strip().lower() != "false"

    try:
        if use_cache and _filters_cache is not None:
            mark("cache_lookup")
            timings["total"] = round((time.perf_counter() - start) * 1000, 2)

            print(
                "[API FILTERS (CACHED)] "
                + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
                flush=True,
            )

            return jsonify({**_filters_cache, "app_timings": timings})

        with get_connection() as conn:
            mark("connection")

            with conn.cursor() as cur:
                filters = {}

                for column in FILTER_COLUMNS:
                    cur.execute(f"""
                        SELECT DISTINCT {column}
                        FROM files
                        WHERE {column} IS NOT NULL
                        ORDER BY {column} ASC
                    """)
                    filters[column] = [str(row[0]) for row in cur.fetchall()]
                    mark(column)

        # Refresh the cache (also done when use_cache=false)
        _filters_cache = filters

        timings["total"] = round((time.perf_counter() - start) * 1000, 2)

        print(
            "[API FILTERS] "
            + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
            flush=True,
        )

        return jsonify({**filters,"app_timings": timings})

    except Exception:
        app.logger.exception("Failed to fetch filters")
        return jsonify(error="Failed to fetch filters."), 500

@app.get("/search-logs/latest")
def latest_log():
    rows = fetch_logs(1)
    return jsonify(rows[0] if rows else None)

@app.get("/search-logs/recent")
def recent_logs():
    try:
        limit = int(request.args.get("limit", 10))
        offset = int(request.args.get("offset", 0))
    except ValueError:
        return jsonify(error="limit and offset must be numbers"), 400

    limit = max(1, min(limit, 100))
    return jsonify(fetch_logs(limit, offset))
    
@app.route("/search", methods=["GET", "POST"])
def search():
    timing_title = "API SEARCH TIMING"  # edit this to change the printed label

    timings = {}
    last = time.perf_counter()
    start = last
    has_search_id = True
    log = {}

    def mark(name):
        nonlocal last
        now = time.perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now 

    try:

        if request.is_json:
            data = request.get_json(silent=True) or {}
        else:
            data = request.form

        q = data.get("q", "").strip()
        search_id = data.get("search_id")
        offset = max(0, int(data.get("offset", 0)))
        dim = int(data.get("dim", 0))
        capture_key = data.get("capture_key")
        filters = data.get("filters", {})

        if isinstance(filters, str):
            filters = json.loads(filters)
            print(f"[API SEARCH] Filters: {filters}")

        if not 0 <= dim < len(EMBED_DIMS):
            return jsonify(error="Invalid dimension"), 400

        image = None
        if request.method == "POST" and search_id is None and "image" in request.files:
            image = Image.open(request.files["image"].stream).convert("RGB")

        mark("request_and_image")

        # Every search has a search_id
        if search_id is None:
            has_search_id = False
            if image is not None:
                search_id = str(uuid.uuid4())
            elif q:
                search_id = hashlib.sha1(f"{q}|{dim}".encode()).hexdigest()
            else:
                return jsonify(total=0, results=[])

        # One cache: search_id -> (query_vector, dim)
        cached = get_cached_query(search_cache, search_id)
        mark("cache_lookup")

        query_timings = {}

        if cached is not None:
            query_vector, cached_dim = cached
            if cached_dim != dim:
                return jsonify(error="Search dimension mismatch."), 400
        else:
            # Expired image search can't be rebuilt without the image or text
            if image is None and not q:
                return jsonify(error="Search expired."), 404

            query_vector, query_timings = encode_query(q, image=image, dim=dim)
            mark("encoding")

            cache_query(search_cache, search_id, (query_vector, dim))
            mark("cache_write")

        filters_for_log = dict(filters)
        limit = int(filters.pop("limit", PAGE))

        total, results, search_timings = search_db(
            query_vector,
            dim=dim,
            offset=offset,
            limit=limit,
            source="db",
            capture_key=capture_key,
            explain=False,
            filters=filters,
        )
        mark("database_search")

        timings["total"] = round((time.perf_counter() - start) * 1000, 2)

        if capture_key is None:
            search_type = "search_id" if has_search_id else "Image" if image is not None else "Text"
            log =log_hit(
                200, q, filters_for_log,
                {**timings, "search": search_timings, "query": query_timings},
                search_type,
                results[0].get("id") if results else None,
                results[0].get("score") if results else None,
                {"session_search_id": search_id},
                EMBED_DIMS[dim],
            )
        
        print(
            f"[{timing_title}] "
            + " | ".join(f"{k}={v}ms" for k, v in timings.items()),
            flush=True,
        )

        return jsonify({
            "total": total,
            "results": results,
            "search_id": search_id,
            "log": log,

        })

    except (ValueError, TypeError) as e:
        log_hit(400, locals().get("q", ""), {}, timings, search_type, None, None, {"error": str(e)})
        return jsonify(error=str(e)), 400

    except Exception:
        app.logger.exception("Search failed")
        log_hit(500, locals().get("q", ""), {}, timings, search_type, None, None, {"error": "Search failed."})
        return jsonify(error="Search failed."), 500

@app.route("/img/<path:rid>")
def img(rid):

    if "/" in rid or "\\" in rid or not rid:
        abort(404)

    key = f"{S3_PREFIX}/{rid}.jpg"

    try:
        url = s3.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": S3_BUCKET,
                "Key": key,
            },
            ExpiresIn=3600,
        )

        return redirect(url)

    except ClientError:
        app.logger.exception("Could not generate S3 URL")
        abort(502)

@app.route("/img/local/<path:rid>")
def img_local(rid):

    if "/" in rid or "\\" in rid or not rid:
        abort(404)

    filename = f"{rid}.jpg"

    try:
        return send_from_directory(
            JPEG_DIR,
            filename,
            mimetype="image/jpeg"
        )

    except (FileNotFoundError, OSError):
        abort(404)

@app.route("/correct", methods=["POST"])
def correct_image():

    data = request.get_json(silent=True) or {}

    try:
        # V2 uses database ID, not an in-memory array index.
        file_id = int(data["id"])

        margin = float(data.get("margin", 0.15))
        preserve_weight = float(data.get("preserve_weight", 2.0))
        lr = float(data.get("lr", 0.01))
        steps = int(data.get("steps", 200))
        search_dim = int(data.get("search_dim", 0))

        wrong_text = data["wrong"]
        correct_text = data["correct"]

        if not 0 <= search_dim < len(EMBED_DIMS):
            return jsonify(error="Invalid dimension"), 400

        if not wrong_text.strip() or not correct_text.strip():
            raise ValueError("Both concepts are required.")

        if "+" in wrong_text or "-" in wrong_text:
            raise ValueError("Wrong text cannot contain '+' or '-'.")

        if "+" in correct_text or "-" in correct_text:
            raise ValueError("Correct text cannot contain '+' or '-'.")

        with db_lock:

            row = fetch_embedding(file_id)

            if row is None or row[2] is None:
                return jsonify(error="Embedding not found."), 404

            _, capture_key, current_vector = row

            target_dim = EMBED_DIMS[search_dim]

            current_vector = np.asarray(
                current_vector,
                dtype=np.float32,
            )[:target_dim]

            with model_lock:
                text_vectors = model.encode(
                    [wrong_text, correct_text],
                    prompt_name="SearchQuery",
                    truncate_dim=target_dim,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )

            updated = contrastive_update(
                image_vector=current_vector,
                wrong_text_vector=text_vectors[0],
                correct_text_vector=text_vectors[1],
                margin=margin,
                preserve_weight=preserve_weight,
                lr=lr,
                steps=steps,
            )

            # IMPORTANT: restore the full 768-dimensional vector.
            # Only the selected prefix was optimized.
            if target_dim < DIM:
                full_vector = np.asarray(
                    fetch_embedding(file_id)[2],
                    dtype=np.float32,
                ).copy()

                full_vector[:target_dim] = updated

                # Renormalize the full vector.
                full_vector /= max(np.linalg.norm(full_vector), 1e-8)

                updated = full_vector

            update_embedding(file_id, capture_key, updated)

        query_cache.clear()
        image_cache.clear()

        return jsonify(
            success=True,
            id=file_id,
            wrong=wrong_text,
            correct=correct_text,
        )

    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400

    except Exception:
        app.logger.exception("Correction failed")
        return jsonify(error="Correction failed."), 500


if __name__ == "__main__":

    print("Checking database...", flush=True)

    if not db_health(prewarm=True):
        raise RuntimeError("Database unavailable.")

    print("Warming up model...", flush=True)

    with model_lock:
        model.encode(
            ["warmup"],
            prompt_name="SearchQuery",
            convert_to_numpy=True,
        )

        dummy_image = Image.new("RGB", (1024, 1024))

        model.encode(
            {"image": dummy_image},
            truncate_dim=DIM,
            normalize_embeddings=True,
            convert_to_numpy=True,
            processing_kwargs=IMG_KWARGS,
        )

        del dummy_image

    print("Checking embedding count...", flush=True)

    with get_connection() as conn:
        with conn.cursor() as cur:
            get_embedding_count(conn)

    print("Ready...", flush=True)

    app.run(host="0.0.0.0",port=8000,debug=False,use_reloader=False,ssl_context='adhoc') #https

    # app.run(host="0.0.0.0",port=8000,debug=False,use_reloader=False) #http

    #TODO: make searches faster