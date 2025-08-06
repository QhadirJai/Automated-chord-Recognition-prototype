from flask import Flask, render_template, request, jsonify
import soundfile as sf
import os
import sounddevice as sd
import numpy as np
import librosa
import uuid
from keras.models import load_model
from joblib import load
from sklearn.preprocessing import LabelEncoder
import tempfile

# Flask App Setup
app = Flask(__name__)

# Load trained model, scaler, and classes
model_path = 'models/cnn_model_with_cqt3.keras'
scaler_path = 'models/scaler3.joblib'
classes_path = 'models/classes3.npy'

try:
    model = load_model(model_path)
    scaler = load(scaler_path)
    classes = np.load(classes_path, allow_pickle=True)
    
    # Initialize label encoder using loaded classes
    label_encoder = LabelEncoder()
    label_encoder.classes_ = classes
except Exception as e:
    print(f"Error loading model or related files: {e}")
    raise

# Define a folder for temporary audio files
TEMP_FOLDER = os.path.join(os.getcwd(), "temp")
os.makedirs(TEMP_FOLDER, exist_ok=True)  # Create the folder if it doesn't exist

# Define a function to extract features
def extract_features_with_cqt(audio_data=None, sr=22050):
    try:
        if audio_data is None:
            raise ValueError("Audio data is required.")

        cqt = librosa.cqt(audio_data, sr=sr, hop_length=512, n_bins=84)
        cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max).mean(axis=1)
        chroma_stft = librosa.feature.chroma_stft(y=audio_data, sr=sr).mean()
        rms = librosa.feature.rms(y=audio_data).mean()
        spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sr).mean()
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sr).mean()

        # Combine all features
        features = np.hstack([cqt_db, chroma_stft, rms, spectral_centroid, spectral_rolloff])

        # Scale features and reshape
        features_scaled = scaler.transform([features])
        return np.expand_dims(features_scaled, axis=-1), None
    except Exception as e:
        return None, str(e)

# Route: Home Page
@app.route('/')
def index():
    return render_template('index.html')  # Create an HTML file for user interaction

# Route: Record Audio and Predict Chord
@app.route('/record', methods=['POST'])
def record_audio():
    try:
        # Set the sampling rate and duration
        sr = 22050
        duration = 30  # Record 5 seconds of audio

        # Record audio from the microphone
        audio_data = sd.rec(int(sr * duration), samplerate=sr, channels=1, dtype='float32')
        sd.wait()  # Wait until recording is finished
        audio_data = audio_data.flatten()  # Flatten the recorded data

        # Save the recorded audio to a temporary file
        temp_audio_dir = os.path.join(app.root_path, 'static', 'recordings')
        os.makedirs(temp_audio_dir, exist_ok=True)  # Ensure the directory exists
        temp_audio_path = os.path.join(temp_audio_dir, f"recording_{uuid.uuid4().hex}.wav")
        sf.write(temp_audio_path, audio_data, sr)  # Save audio data to the file

        # Segment the audio into 1-second chunks (50% overlap)
        chunk_duration = 1  # seconds
        hop_length = int(chunk_duration * sr // 2)  # 50% overlap
        num_chunks = (len(audio_data) - sr * chunk_duration) // hop_length + 1
        predicted_chords = []

        for i in range(num_chunks):
            start = i * hop_length
            end = start + sr * chunk_duration
            chunk = audio_data[start:end]

            # Skip if chunk is too small
            if len(chunk) < sr * chunk_duration:
                continue

            # Extract features for the chunk
            features, error = extract_features_with_cqt(audio_data=chunk, sr=sr)
            if features is None:
                os.remove(temp_audio_path)
                return jsonify({"error": f"Feature extraction failed for chunk {i}: {error}"}), 500

            # Predict the chord for the chunk
            prediction = model.predict(features)
            predicted_label = np.argmax(prediction, axis=1)[0]
            predicted_chord = label_encoder.inverse_transform([predicted_label])[0]
            confidence = prediction[0][predicted_label] * 100

            predicted_chords.append({
                "chord": predicted_chord,
                "confidence": f"{confidence:.2f}%",
                "timestamp": i * (chunk_duration / 2)  # Timestamp in seconds
            })

        # Return the predicted chords and the path to the recorded audio for playback
        return jsonify({
            "predicted_chords": predicted_chords,
            "audio_path": f"/static/recordings/{os.path.basename(temp_audio_path)}"  # Public path to the audio file
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Route: Upload Audio File and Predict Chord
@app.route('/upload', methods=['POST'])
def upload_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['audio']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio_file:
            file.save(temp_audio_file.name)
            temp_audio_path = temp_audio_file.name

        audio_data, sr = librosa.load(temp_audio_path, sr=22050)

        chunk_duration = 1  # seconds
        hop_length = int(chunk_duration * sr // 2)  # 50% overlap
        num_chunks = (len(audio_data) - sr * chunk_duration) // hop_length + 1
        predicted_chords = []

        for i in range(num_chunks):
            start = i * hop_length
            end = start + sr * chunk_duration
            chunk = audio_data[start:end]

            if len(chunk) < sr * chunk_duration:
                continue

            features, error = extract_features_with_cqt(audio_data=chunk, sr=sr)
            if features is None:
                os.remove(temp_audio_path)
                return jsonify({"error": f"Feature extraction failed: {error}"}), 500

            prediction = model.predict(features)
            predicted_label = np.argmax(prediction, axis=1)[0]
            predicted_chord = label_encoder.inverse_transform([predicted_label])[0]
            confidence = prediction[0][predicted_label] * 100

            predicted_chords.append({
                "chord": predicted_chord,
                "confidence": f"{confidence:.2f}%",
                "timestamp": i * (chunk_duration / 2)  # Timestamp in seconds
            })

        os.remove(temp_audio_path)

        return jsonify({
            "predicted_chords": predicted_chords
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)