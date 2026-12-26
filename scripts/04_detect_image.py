import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture("data/day.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read video - check the path")
    exit()

results = model(frame, classes=[2, 5, 7], conf=0.4)
boxes = results[0].boxes

for box in boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    name = model.names[int(box.cls[0])]
    conf = float(box.conf[0])
    print(name, round(conf, 2), (x1, y1), (x2, y2))

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

print("Vehicles found:", len(boxes))

cv2.namedWindow("YOLO", cv2.WINDOW_NORMAL)
cv2.imshow("YOLO", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()