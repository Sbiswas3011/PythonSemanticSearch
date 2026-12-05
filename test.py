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


import numpy as np

data = np.load("shards/shard_0051328.npz", allow_pickle=True)

print(data["ids"][-1])

print("Keys:", data.files)

for key in data.files:
    arr = data[key]
    print(f"\n{key}")
    print("  Shape:", arr.shape)
    print("  Dtype:", arr.dtype)
    print("  First 5:", arr[:5])