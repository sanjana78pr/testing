# Emotion-Music-Recommender

Project layout (created by script):

Emotion-Music-Recommender/
│
├── model/
│   └── emotion_model.h5
│
├── data/
│   ├── fer2013.csv
│   └── spotify.csv
│
├── train_model.py
├── emotion_detection.py
├── recommender.py
└── app.py

Quick start:

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the Flask app:

```bash
python app.py
```

3. Replace placeholder logic in `train_model.py`, `emotion_detection.py`, and
   `recommender.py` with your real implementations and place your trained
   model at `model/emotion_model.h5`.
