import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Emotion mapping exactly as requested
emotion_dict = {
    0: 'Angry', 
    1: 'Disgust', 
    2: 'Fear', 
    3: 'Happy', 
    4: 'Sad', 
    5: 'Surprise', 
    6: 'Neutral'
}

# Global variables to load model once
emotion_model = None
face_cascade = None

def init_detector():
    """
    Initializes the trained CNN model and OpenCV Haar cascade for face detection.
    """
    global emotion_model, face_cascade
    
    if emotion_model is None:
        model_path = 'model/emotion_model.h5'
        if not os.path.exists(model_path):
            print(f"Model file not found at {model_path}. Train the model first.")
            return False
            
        emotion_model = load_model(model_path)
            
    if face_cascade is None:
        # Load the built-in OpenCV Haar cascade for frontal face
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        
    return True

def detect_emotion_on_frame(frame):
    """
    Takes an OpenCV frame (BGR format), detects face, predicts emotion,
    and returns the annotated frame and the detected emotion.
    """
    # If initialization fails, return original frame and 'Neutral' fallback
    if not init_detector():
        return frame, "Neutral"
        
    # Convert image to grayscale for face detection and emotion prediction
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
    
    detected_emotion = "Neutral" # Default emotion
    
    for (x, y, w, h) in faces:
        # Draw a bounding box around the detected face
        cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (0, 255, 0), 2)
        
        # Crop the face from the grayscale image
        roi_gray = gray_frame[y:y + h, x:x + w]
        
        try:
            # Preprocess the cropped face (resize to 48x48, normalize and add dimensions)
            cropped_img = cv2.resize(roi_gray, (48, 48))
            cropped_img = np.expand_dims(np.expand_dims(cropped_img, -1), 0)
            cropped_img = cropped_img.astype('float32') / 255.0
            
            # Predict emotion using the loaded CNN model
            prediction = emotion_model.predict(cropped_img, verbose=0)
            maxindex = int(np.argmax(prediction))
            detected_emotion = emotion_dict[maxindex]
            
            # Display emotion label on the frame
            cv2.putText(frame, detected_emotion, (x, y - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            
        except Exception as e:
            # Skip if error occurs during preprocessing or prediction
            print(f"Error during prediction: {e}")
            pass
            
    return frame, detected_emotion
