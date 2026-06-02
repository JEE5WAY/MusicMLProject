import pandas as pd
import joblib

# 1. Load the saved computer brain
model_path = 'models/music_model.joblib'
model = joblib.load(model_path)
print("Model loaded successfully!")

# 2. Define a custom song's features
# We will simulate a hard-hitting, modern melodic track:
# High bounce (danceability), heavy energy, a loud modern mix, and a wavy 130 BPM tempo.
custom_song = pd.DataFrame([{
    'danceability': 0.82,
    'energy': 0.78,
    'loudness': -5.2,
    'tempo': 130.0
}])

# 3. Predict the popularity score
# .predict() returns an array, so we grab the first element [0]
prediction = model.predict(custom_song)[0]

print("\n=== CUSTOM TRACK ANALYSIS ===")
print(f"• Danceability : {custom_song['danceability'][0]}")
print(f"• Energy       : {custom_song['energy'][0]}")
print(f"• Loudness     : {custom_song['loudness'][0]} dB")
print(f"• Tempo        : {custom_song['tempo'][0]} BPM")
print("------------------------------")
print(f"Predicted Popularity Score: {prediction:.2f} / 100")
print("==============================")