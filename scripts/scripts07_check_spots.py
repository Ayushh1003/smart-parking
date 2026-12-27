import json
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO = "data/day.mp4"
SPOTS_FILE = "spots.json"
SKIP = 10
CONF = 0.4
THRESHOLD = 0.3

with open(SPOTS_FILE) as f:
    spots = json.load(f)

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    print("Could not open video")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

masks = []
for spot in spots:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(spot, dtype=np.int32)], 1)
    masks.append(mask)

cv2.namedWindow("Parking", cv2.WINDOW_NORMAL)
frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    if frame_num % SKIP != 0:
        continue

    results = model(frame, classes=[2, 5, 7], conf=CONF, verbose=False)
    scores = [0.0] * len(spots)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        overlaps = [m[y1:y2, x1:x2].sum() / m.sum() for m in masks]
        best = int(np.argmax(overlaps))
        scores[best] = max(scores[best], overlaps[best])

    free = 0
    for i, spot in enumerate(spots):
        if scores[i] >= THRESHOLD:
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)
            free += 1
        cv2.polylines(frame, [np.array(spot, dtype=np.int32)], True, color, 3)
        cv2.putText(frame, f"{i + 1}: {scores[i] * 100:.0f}%", tuple(spot[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"Free: {free} / {len(spots)}", (60, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imshow("Parking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()