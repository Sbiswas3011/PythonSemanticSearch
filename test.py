# # import cv2

# # cap = cv2.VideoCapture("rtsp://localhost:8554/drone")

# # while True:
# #     ret, frame = cap.read()
# #     if not ret:
# #         continue

# #     cv2.imshow("DJI Feed", frame)

# #     if cv2.waitKey(1) == ord("q"):
# #         break

# # cap.release()
# # cv2.destroyAllWindows()


from pathlib import Path
import boto3
import psycopg
from botocore.exceptions import ClientError
from concurrent.futures import ThreadPoolExecutor, as_completed
from botocore.config import Config
from tqdm import tqdm

DATABASE_URL = "postgres://postgres:skulblaka3011@localhost:5432/photo_search?sslmode=disable"
JPEG_DIR = Path(r"C:\Users\JAYANTA\Desktop\PythonCases\jpegs_v2")
BUCKET="thumbnail-s3-semanticsearch"
PREFIX="jpegs_v2"



def get_rename_mapping(database_url=DATABASE_URL):
    """
    Returns:
        {
            "capture_key": file_id,
            "parent_capture_key_123": file_id,
        }
    """

    sql = """
        SELECT
            CASE
                WHEN f.parent_capture_key IS NOT NULL
                    THEN f.parent_capture_key::text || '_' || f.id::text
                WHEN f.capture_key IS NOT NULL
                    THEN f.capture_key::text
            END AS jpeg_id,
            f.id AS file_id
        FROM files f
        WHERE NOT EXISTS (
            SELECT 1
            FROM extraction_audit e
            WHERE e.file_id = f.id
        )
        AND (
            f.parent_capture_key IS NOT NULL
            OR f.capture_key IS NOT NULL
        )
    """

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

    mapping = {}

    for jpeg_id, file_id in rows:
        if jpeg_id in mapping:
            raise ValueError(f"Duplicate JPEG ID: {jpeg_id}")

        mapping[jpeg_id] = file_id

    print(f"Mappings loaded: {len(mapping):,}")

    return mapping


def rename_local_images(mapping, jpeg_dir=JPEG_DIR, dry_run=True):
    jpeg_dir = Path(jpeg_dir)

    renamed = 0
    missing = 0
    missing_local = 0
    collisions = 0

    for jpeg_id, file_id in tqdm(mapping.items(), desc="Local images"):

        source = jpeg_dir / f"{jpeg_id}.jpg"
        if not source.exists():
            source = jpeg_dir / f"{jpeg_id}.jpeg"

        target = jpeg_dir / f"{file_id}.jpg"

        if not source.exists():
            if target.exists():
                missing_local += 1
                continue

            missing += 1
            continue

        if target.exists():
            collisions += 1
            continue

        if not dry_run:
            source.rename(target)

        renamed += 1

    print(
        f"Local | renamed: {renamed:,} | "
        f"missing: {missing:,} | collisions: {collisions:,} | missing_local: {missing_local:,}"
    )

    return renamed


def rename_s3_images(
    mapping,
    bucket=BUCKET,
    prefix=PREFIX,
    region="ap-south-1",
    workers=32,
    dry_run=True,
):
    prefix = prefix.strip("/")
    base = f"{prefix}/" if prefix else ""

    session = boto3.Session(region_name=region)

    s3 = session.client(
        "s3",
        config=Config(
            max_pool_connections=workers + 5,
            retries={"max_attempts": 5, "mode": "adaptive"},
        ),
    )

    # List existing objects once
    print("Listing S3 objects...")

    existing = set()
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=base):
        existing.update(obj["Key"] for obj in page.get("Contents", []))

    print(f"Found {len(existing):,} objects")

    renamed = 0
    missing = 0
    missing_local = 0
    collisions = 0
    tasks = []

    # Identify rename operations (same logic as local)
    for jpeg_id, file_id in tqdm(mapping.items(), desc="S3 images"):

        source = f"{base}{jpeg_id}.jpg"
        if source not in existing:
            source = f"{base}{jpeg_id}.jpeg"

        target = f"{base}{file_id}.jpg"

        if source not in existing:
            if target in existing:
                missing_local += 1
                continue

            missing += 1
            continue

        if target in existing:
            collisions += 1
            continue

        tasks.append((source, target, file_id))
        renamed += 1

    print(
        f"S3 | renamed: {renamed:,} | "
        f"missing: {missing:,} | collisions: {collisions:,} | "
        f"missing_local: {missing_local:,}"
    )

    if dry_run:
        return renamed

    # Copy + delete in parallel
    def rename_one(task):
        source, target, file_id = task

        s3.copy_object(
            Bucket=bucket,
            Key=target,
            CopySource={"Bucket": bucket, "Key": source},
            MetadataDirective="COPY",
        )

        s3.delete_object(Bucket=bucket, Key=source)

        return source, target, file_id

    successful = []
    failed = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(rename_one, task): task
            for task in tasks
        }

        with tqdm(total=len(tasks), desc="Renaming S3", unit="objects") as pbar:
            for future in as_completed(futures):
                try:
                    successful.append(future.result())
                except Exception as e:
                    failed.append({
                        "task": futures[future],
                        "error": repr(e),
                    })

                pbar.update(1)

    print(f"\nS3 | renamed: {len(successful):,} | failed: {len(failed):,}")

    return successful, failed


def rename_jpegs_everywhere(
    jpeg_dir=JPEG_DIR,
    bucket=BUCKET,
    prefix=PREFIX,
    database_url=DATABASE_URL,
    region="ap-south-1",
    dry_run=True,
):
    mapping = get_rename_mapping(database_url)

    print(f"\nMappings: {len(mapping):,}")
    print(f"Directory: {jpeg_dir}")
    print(f"S3: s3://{bucket}/{prefix}/")
    print(f"Dry run: {dry_run}")

    # local_count = rename_local_images(
    #     mapping,
    #     jpeg_dir=jpeg_dir,
    #     dry_run=dry_run,
    # )

    successful,failed = rename_s3_images(
        mapping,
        bucket=bucket,
        prefix=prefix,
        region=region,
        dry_run=dry_run,
    )

    # audit_count = update_s3_audit(
    #     successful,
    #     jpeg_dir=jpeg_dir,
    #     bucket=bucket,
    #     database_url=database_url,
    #     dry_run=dry_run,
    # )

    print("\nComplete")
    # print(f"Local renames: {local_count:,}")
    print(f"S3 renames: {len(successful):,}")
    # print(f"Audit rows: {audit_count:,}")

    return {
        "mapping": len(mapping),
        # "local_renames": local_count,
        "s3_renames": len(successful),
        # "audit_updates": audit_count,
    }


result = rename_jpegs_everywhere(
    jpeg_dir="jpegs_v2",
    dry_run=False,
)
