import pandas as pd
import os

def recommend(emotion, top_n=5):
    """
    Reads the Spotify dataset, maps the detected emotion to specific audio features 
    (like valence, energy, and tempo), and returns a list of recommended songs.
    """
    csv_path = 'data/spotify.csv'
    
    # Fallback if file doesn't exist
    if not os.path.exists(csv_path):
        return [
            "Dataset not found. Please add data/spotify.csv",
            "Mock Song 1 - Happy Tunes",
            "Mock Song 2 - Calm Melodies",
            "Mock Song 3 - Energetic Beats"
        ][:top_n]
        
    try:
        # Load dataset
        df = pd.read_csv(csv_path)
    except Exception as e:
        return [f"Error reading dataset: {e}"]
        
    # Make sure we have the required columns for filtering
    needed_cols = ['track_name', 'artists', 'valence', 'energy', 'tempo']
    
    # If the user's dataset doesn't perfectly match
    if not all(col in df.columns for col in needed_cols):
        # Just grab random track names if available
        if 'track_name' in df.columns:
            sampled = df.sample(n=min(top_n, len(df)))
            return sampled['track_name'].tolist()
        return ["Invalid CSV Format - 'track_name' column missing."]
        
    # Semantic Mapping Rules based on emotion
    if emotion == 'Happy':
        # Happy: High valence (positive mood) and high energy
        filtered_df = df[(df['valence'] > 0.6) & (df['energy'] > 0.5)]
    elif emotion == 'Sad':
        # Sad: Low valence (negative mood)
        filtered_df = df[df['valence'] < 0.4]
        # Sort by lowest valence first if you want the "saddest" ones
        filtered_df = filtered_df.sort_values(by='valence')
    elif emotion == 'Angry':
        # Angry: High energy and lower valence
        filtered_df = df[(df['energy'] > 0.7) & (df['valence'] < 0.5)]
        filtered_df = filtered_df.sort_values(by='energy', ascending=False)
    elif emotion == 'Neutral':
        # Relaxed/Neutral: Moderate valence, lower tempo
        filtered_df = df[(df['valence'] >= 0.4) & (df['valence'] <= 0.6) & (df['tempo'] < 100)]
    elif emotion == 'Surprise':
        # Surprise: High energy and fast tempo
        filtered_df = df[(df['energy'] > 0.7) & (df['tempo'] > 120)]
    elif emotion in ['Fear', 'Disgust']:
        # Low valence
        filtered_df = df[df['valence'] < 0.4]
    else:
        filtered_df = df
        
    # If the filtering is too restrictive and we get fewer than top_n songs, fallback to all data
    if len(filtered_df) < top_n:
        filtered_df = df
        
    # Sample top_n random items to provide variety on each recommendation
    sampled = filtered_df.sample(n=top_n)
    
    recommendations = []
    for _, row in sampled.iterrows():
        # Formatting output string
        song_info = f"{row['track_name']} - {row['artists']}"
        
        # Simple cleanup (e.g., removing brackets from artists list if dataset is formatted that way)
        song_info = song_info.replace("['", "").replace("']", "").replace("', '", ", ")
        
        recommendations.append(song_info)
        
    return recommendations
