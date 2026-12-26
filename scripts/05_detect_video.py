import cv2
from ultralytics import YOLO

SKIP = 10

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("data/day.mp4")

if not cap.isOpened():
    print("Could not open video")
    exit()

cv2.namedWindow("YOLO video", cv2.WINDOW_NORMAL)
frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_num += 1
    if frame_num % SKIP != 0:
        continue

    results = model(frame, classes=[2, 5, 7], conf=0.4, verbose=False)
    boxes = results[0].boxes

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"Vehicles: {len(boxes)}", (60, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    cv2.imshow("YOLO video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()