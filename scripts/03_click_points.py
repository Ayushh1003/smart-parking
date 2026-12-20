import cv2
import numpy as np

img = cv2.imread("data/test.jpg")
points = []

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Clicked: ({x}, {y})")

cv2.namedWindow("Click corners")
cv2.setMouseCallback("Click corners", on_click)

while True:
    display = img.copy()
    for p in points:
        cv2.circle(display, p, 5, (0, 0, 255), -1)
    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(display, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

    cv2.imshow("Click corners", display)
    key = cv2.waitKey(20) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        points.clear()

print("Final polygon:", points)
cv2.destroyAllWindows()