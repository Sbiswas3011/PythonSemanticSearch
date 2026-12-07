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
import numpy as np

# SHARD_DIR = Path("shards")
# for shard in sorted(Path(SHARD_DIR).glob("shard_*.npz")):
#     if shard.name.endswith(".tmp.npz"):
#         continue

#     with np.load(shard, allow_pickle=True) as p:
#         print(
#             shard.name,
#             "ids:", p["ids"].dtype,
#             "capture_keys:", p["capture_keys"].dtype,
#             "vectors:", p["vectors"].dtype,
#             "shape:", p["capture_keys"].shape
#         )

with np.load("embeddingsv2.npz", allow_pickle=True) as p:
    print(
        # shard.name,
        "ids:", p["ids"].dtype,
        "capture_keys:", p["capture_keys"].dtype,
        "vectors:", p["vectors"].dtype,
        "shape:", p["capture_keys"].shape
    )