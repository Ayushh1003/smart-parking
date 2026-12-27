import json
import cv2
import numpy as np

VIDEO = "data/day.mp4"
SPOTS_FILE = "spots.json"

spots = []
points = []

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        if len(points) == 4:
            spots.append(points.copy())
            points.clear()

cap = cv2.VideoCapture(VIDEO)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read video - check the path")
    exit()

cv2.namedWindow("Mark spots", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Mark spots", on_click)

while True:
    view = frame.copy()

    for i, spot in enumerate(spots):
        cv2.polylines(view, [np.array(spot, dtype=np.int32)], True, (0, 255, 0), 2)
        cv2.putText(view, str(i + 1), tuple(spot[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    for p in points:
        cv2.circle(view, tuple(p), 5, (0, 0, 255), -1)

    cv2.imshow("Mark spots", view)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("u"):
        if points:
            points.pop()
        elif spots:
            spots.pop()
    elif key == ord("s"):
        with open(SPOTS_FILE, "w") as f:
            json.dump(spots, f)
        print(f"Saved {len(spots)} spots")
    elif key == ord("q"):
        break

cv2.destroyAllWindows()