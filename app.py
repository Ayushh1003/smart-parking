import json
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

VIDEO = "data/day.mp4"
SPOTS_FILE = "spots.json"
SKIP = 10
CONF = 0.4
THRESHOLD = 0.3
HOLD = 10

st.set_page_config(page_title="Smart Parking", layout="wide")
st.title("🚗 Smart Parking Dashboard")

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

with open(SPOTS_FILE) as f:
    spots = json.load(f)

second = st.slider("Start from second", 0, 400, 0)
play = st.toggle("Play video")

col1, col2, col3 = st.columns(3)
free_box = col1.empty()
occupied_box = col2.empty()
col3.metric("Total spots", len(spots))
st.subheader("Spot map")
map_box = st.empty()
order = sorted(range(len(spots)), key=lambda i: np.mean(spots[i], axis=0)[0])
picture = st.empty()

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

masks = []
for spot in spots:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(spot, dtype=np.int32)], 1)
    masks.append(mask)

status = [None] * len(spots)
streak = [0] * len(spots)

while True:
    ret, frame = cap.read()
    if not ret:
        st.info("Video finished, or it could not be read")
        break

    results = model(frame, classes=[2, 5, 7], conf=CONF, verbose=False)
    scores = [0.0] * len(spots)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        overlaps = [m[y1:y2, x1:x2].sum() / m.sum() for m in masks]
        best = int(np.argmax(overlaps))
        scores[best] = max(scores[best], overlaps[best])

    free = 0
    for i, spot in enumerate(spots):
        seen = scores[i] >= THRESHOLD
        if status[i] is None:
            status[i] = seen

        if seen == status[i]:
            streak[i] = 0
        else:
            streak[i] += 1
            if streak[i] >= HOLD:
                status[i] = seen
                streak[i] = 0

        if status[i]:
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)
            free += 1

        pts = np.array(spot, dtype=np.int32)
        cx, cy = pts.mean(axis=0).astype(int).tolist()
        cv2.polylines(frame, [pts], True, color, 3)
        cv2.putText(frame, str(i + 1), (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    free_box.metric("Free", free)
    occupied_box.metric("Occupied", len(spots) - free)
    picture.image(frame, channels="BGR")
    cards = ""
    for i in order:
        if status[i]:
            text, bg = "Occupied", "#c0392b"
        else:
            text, bg = "Free", "#1e8449"
        cards += f'<div style="flex:1; background:{bg}; color:white; padding:20px; border-radius:8px; text-align:center"><b>Spot {i + 1}</b><br>{text}</div>'
    map_box.markdown(f'<div style="display:flex; gap:10px">{cards}</div>', unsafe_allow_html=True)
        
    

    if not play:
        break

    for _ in range(SKIP - 1):
        cap.grab()

cap.release()