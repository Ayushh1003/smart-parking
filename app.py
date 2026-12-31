import json
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

VIDEO = "data/day.mp4"
SPOTS_FILE = "spots.json"
CONF = 0.4
THRESHOLD = 0.3

st.set_page_config(page_title="Smart Parking", layout="wide")
st.title("🚗 Smart Parking Dashboard")

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

with open(SPOTS_FILE) as f:
    spots = json.load(f)

second = st.slider("Go to second", 0, 400, 0)

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
ret, frame = cap.read()
cap.release()

if not ret:
    st.error("Could not read the video - check the path")
    st.stop()

masks = []
for spot in spots:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(spot, dtype=np.int32)], 1)
    masks.append(mask)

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

    pts = np.array(spot, dtype=np.int32)
    cx, cy = pts.mean(axis=0).astype(int).tolist()
    cv2.polylines(frame, [pts], True, color, 3)
    cv2.putText(frame, str(i + 1), (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

col1, col2, col3 = st.columns(3)
col1.metric("Free", free)
col2.metric("Occupied", len(spots) - free)
col3.metric("Total spots", len(spots))

st.image(frame, channels="BGR")

