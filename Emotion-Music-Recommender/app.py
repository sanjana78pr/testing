import streamlit as st
import cv2
from emotion_detection import detect_emotion_on_frame
from recommender import recommend
import time

# Set Streamlit page config
st.set_page_config(page_title="Emotion Music Recommender", layout="wide", initial_sidebar_state="expanded")

st.title("🎵 Emotion-Based Music Recommender")
st.markdown("This app captures your webcam input, predicts your emotion using AI, and recommends Spotify songs dynamically.")

# Layout styling with two columns
col1, col2 = st.columns([1, 1])

# UI component for Webcam
with col1:
    st.header("📷 Webcam Feed")
    run_camera = st.checkbox("Toggle Webcam On/Off")
    FRAME_WINDOW = st.image([], caption="Real-time Emotion Detection")

# UI component for Recommendations
with col2:
    st.header("🎶 Recommendations")
    emotion_container = st.empty()
    songs_container = st.empty()

# We will initialize the camera only when checked
try:
    camera = cv2.VideoCapture(0)
except Exception as e:
    st.error(f"Failed to connect to camera: {e}")
    camera = None

if run_camera and camera is not None and camera.isOpened():
    # Variables to track frame count and smoothen UI updates
    frame_counter = 0
    current_emotion = ""
    
    while run_camera:
        ret, frame = camera.read()
        if not ret:
            st.warning("Failed to receive frame from webcam.")
            break
            
        # Flip the frame laterally for a natural mirror-like view
        frame = cv2.flip(frame, 1)
        
        # Predict emotion on the current frame
        output_frame, detected_emotion = detect_emotion_on_frame(frame)
        
        # Convert color from BGR (OpenCV) to RGB (Streamlit)
        output_frame_rgb = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
        
        # Display the video output dynamically
        FRAME_WINDOW.image(output_frame_rgb, use_container_width=True)
        
        # Optimization: only fetch new recommendations if the emotion changes
        # or every N frames to avoid UI flickering and CPU overload
        frame_counter += 1
        if frame_counter % 10 == 0 or current_emotion != detected_emotion:
            current_emotion = detected_emotion
            
            # Show the detected emotion
            emotion_container.success(f"### Current Mood: {current_emotion}")
            
            # Retrieve recommended songs
            songs = recommend(current_emotion, top_n=5)
            
            # Display songs using markdown bullets
            markdown_bullets = "\n".join([f"- **{song}**" for song in songs])
            songs_container.markdown(f"**Recommended Songs for {current_emotion}:**\n{markdown_bullets}")
            
else:
    if camera is not None and camera.isOpened():
        camera.release()
    st.info("Check the 'Toggle Webcam On/Off' box to begin detection.")
