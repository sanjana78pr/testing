import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
import os

def load_data(csv_path):
    """
    Loads FER-2013 dataset.
    FER-2013 contains 'emotion' and 'pixels' columns.
    Emotions are numbered 0-6.
    """
    data = pd.read_csv(csv_path)
    
    # Extract pixels and emotions
    pixels = data['pixels'].tolist()
    
    width, height = 48, 48
    faces = []
    
    # Convert space-separated pixel strings to 48x48 numpy arrays
    for pixel_sequence in pixels:
        face = [int(pixel) for pixel in pixel_sequence.split(' ')]
        face = np.asarray(face).reshape(width, height)
        faces.append(face)
        
    faces = np.asarray(faces)
    faces = np.expand_dims(faces, -1) # Add channel dimension (48, 48, 1)
    
    # One-hot encode emotions (0-6)
    emotions = pd.get_dummies(data['emotion']).values
    
    # Normalize data
    faces = faces.astype('float32')
    faces = faces / 255.0
    
    return faces, emotions

def build_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Builds a CNN model using Keras.
    """
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        Flatten(),
        Dense(1024, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    csv_path = "data/fer2013.csv"
    model_save_path = "model/emotion_model.h5"
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please provide the FER-2013 dataset.")
        exit()
        
    print("Loading data... This may take a few moments.")
    X, y = load_data(csv_path)
    print(f"Data loaded: {X.shape[0]} samples")
    
    print("Building CNN model...")
    model = build_model()
    model.summary()
    
    print("Training model...")
    # Train the model. In a real scenario, use more epochs (e.g., 50-100)
    model.fit(X, y, batch_size=64, epochs=30, validation_split=0.2)
    
    # Create model directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)
    print("Model saved successfully!")
