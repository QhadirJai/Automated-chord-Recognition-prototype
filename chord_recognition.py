import os
from flask import Flask, request, render_template, jsonify
import librosa
import numpy as np
from tensorflow.keras.models import load_model
from joblib import load

# Initialize Flask App
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load the trained model and scaler
model_path = os.path.join('models', 'cnn_model_with_cqt.keras')
scaler_path = os.path.join('models', 'scaler.joblib')
classes_path = os.path.join('models', 'classes.npy')

model = load_model(model_path)
scaler = load(scaler_path)
classes = np.load(classes_path, allow_pickle=True)

# Feature extraction function
def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=22050)
    cqt = librosa.cqt(y, sr=sr, hop_length=512, n_bins=84)
    cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max).mean(axis=1)

    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr).mean()
    rms = librosa.feature.rms(y=y).mean()
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()

    # Combine all features
    features = np.hstack([cqt_db, chroma_stft, rms, spectral_centroid, spectral_rolloff])
    return features

# Endpoint for processing audio and predicting chord
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:  # Check if the key 'file' exists in the request
        return jsonify({'error': 'No file provided!'}), 400

    file = request.files['file']  # Get the file
    if file.filename == '':
        return jsonify({'error': 'No file selected!'}), 400

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    try:
        # Process the audio file and predict the chord
        features = extract_features(file_path)
        features_scaled = scaler.transform([features])
        features_reshaped = np.expand_dims(features_scaled, axis=-1)  # Add channel dimension

        prediction = model.predict(features_reshaped)
        predicted_class = classes[np.argmax(prediction, axis=1)[0]]
        return jsonify({'predicted_chord': predicted_class}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500
