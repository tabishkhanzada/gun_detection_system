import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
import numpy as np
import os

st.title("YOLO11 gun identify")

# 1. Load Model
model = YOLO("best.pt")

# 2. Upload Video
video_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

if video_file:
    # Temporary file mein save karein
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    
    cap = cv2.VideoCapture(tfile.name)
    
    # Video properties for saving
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Output video file setup
    output_path = "processed_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    stframe = st.empty()  # Video display placeholder
    st.info("Processing frames... Please wait.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO11 Inference
        results = model(frame, stream=True)

        for result in results:
            # Annotate frame
            annotated_frame = result.plot()
            
            # Save frame to output file
            out.write(annotated_frame)
            
            # Display frame in Streamlit
            # Note: use_column_width=True aapke version ke liye
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            stframe.image(frame_rgb, channels="RGB", use_column_width=True)

    cap.release()
    out.release()
    st.success("Processing Complete!")

    # 3. Download Button
    with open(output_path, "rb") as file:
        st.download_button(
            label="Download Processed Video",
            data=file,
            file_name="detected_mask_video.mp4",
            mime="video/mp4"
        )