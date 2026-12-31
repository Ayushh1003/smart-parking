import json
import cv2
import numpy as np
import streamlit as st

VIDEO = "data/day.mp4"
SPOTS_FILE = "spots.json"

st.set_page_config(page_title="Smart Parking", layout="wide")
st.title("🚗 Smart Parking Dashboard")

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

for i, spot in enumerate(spots):
    pts = np.array(spot, dtype=np.int32)
    cx, cy = pts.mean(axis=0).astype(int).tolist()
    cv2.polylines(frame, [pts], True, (0, 255, 255), 3)
    cv2.putText(frame, str(i + 1), (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

st.metric("Total spots", len(spots))
st.image(frame, channels="BGR")

