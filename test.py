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

import json
from pathlib import Path
import psycopg


def find_missing_jpegs(image_dir, output_file="missing_jpegs.jsonl"):
    image_dir = Path(image_dir)

    jpeg_ids = {p.stem for p in image_dir.glob("*.jpg")}

    sql = """
        SELECT id, path, filename, size, capture_key, parent_capture_key
        FROM files
        WHERE capture_key IS NOT NULL
           OR parent_capture_key IS NOT NULL
    """

    missing = 0
    checked = 0

    with psycopg.connect(
        "postgres://postgres:skulblaka3011@localhost:5432/photo_search?sslmode=disable"
    ) as conn:

        with conn.cursor() as cur, open(output_file, "w", encoding="utf-8") as f:
            cur.execute(sql)

            for row in cur:
                checked += 1

                file_id, path, filename, size, capture_key, parent_capture_key = row

                if parent_capture_key is not None:
                    expected_name = f"{parent_capture_key}_{file_id}"
                    record_type = "child"
                else:
                    expected_name = str(capture_key)
                    record_type = "parent"

                if expected_name not in jpeg_ids:
                    f.write(json.dumps({
                        "id": file_id,
                        "path": path,
                        "filename": filename,
                        "size": size,
                        "capture_key": str(capture_key) if capture_key else None,
                        "parent_capture_key": str(parent_capture_key) if parent_capture_key else None,
                        "record_type": record_type,
                        "expected_jpeg": expected_name + ".jpg"
                    }, default=str) + "\n")

                    missing += 1

    print(f"DB records checked: {checked}")
    print(f"Records with JPEG: {checked - missing}")
    print(f"Missing JPEGs: {missing}")
    print(f"Output: {output_file}")


# find_missing_jpegs(
#     r"C:\Users\JAYANTA\Desktop\PythonCases\jpegs_v2"
# )

# import json

# total = 0
# error_count = 0

# with open("extract_results.jsonl", encoding="utf-8") as f:
#     for line in f:
#         if not line.strip():
#             continue

#         record = json.loads(line)
#         total += 1

#         if record.get("errors"):
#             error_count += 1

# print("Total records:", total)
# print("Records with errors:", error_count)
# print("Records without errors:", total - error_count)

from pathlib import Path
import numpy as np

shard_dir = Path("shards")

for shard in sorted(shard_dir.glob("shard_*.npz")):
    if shard.name.endswith(".tmp.npz"):
        continue

    with np.load(shard, allow_pickle=True) as data:
        ids = data["ids"].copy()
        capture_keys = data["capture_keys"].copy()
        vectors = data["vectors"].copy()

    # Convert None to empty string
    capture_keys = np.asarray(
        ["" if x is None else str(x) for x in capture_keys],
        dtype=str
    )

    tmp = shard.with_name(shard.stem + ".tmp.npz")

    np.savez(
        tmp,
        ids=ids,
        capture_keys=capture_keys,
        vectors=vectors
    )

    tmp.replace(shard)

    print(f"Converted {shard.name}: {len(ids):,} records")

print("All shards converted.")