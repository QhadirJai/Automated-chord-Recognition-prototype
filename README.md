🎵 Automated Chord Recognition Prototype using CNN

Project Type: Final Year Project (FYP) — Universiti Teknologi MARA (UiTM)
Supervisor: Dr. Najiahtul Syafiqah Ismail
Date: January 2025

🧠 Overview

The Automated Chord Recognition Prototype is a deep learning–based system designed to recognize and classify musical chords from audio inputs using a Convolutional Neural Network (CNN) model.
This project demonstrates how machine learning can enhance music information retrieval by providing accurate, automated chord recognition for educational and music production applications.

🎯 Objectives

Automate the process of recognizing chords from raw audio signals.

Develop a CNN-based model for chord classification.

Integrate the trained model into a web-based user interface built with Flask.

Evaluate system performance on real-world guitar chord datasets.

⚙️ Tech Stack
Category	Tools / Frameworks
Programming Language	Python 3.11+
Frameworks	TensorFlow, Keras, Flask
Audio Processing	Librosa, NumPy, SciPy
Visualization	Matplotlib, Seaborn
Web Interface	Flask (HTML, CSS, JS)
Model Storage	.h5 trained CNN model
Version Control	Git & GitHub
IDE / Editor	Visual Studio Code
🗂️ Folder Structure
Automated-chord-Recognition-prototype/
│
├── static/                  # Static files (CSS, JS, media, etc.)
│   ├── bg1.mp4              # Background video (ignored in .gitignore)
│   └── style.css
│
├── templates/               # HTML templates for Flask
│   ├── index.html
│   └── result.html
│
├── models/                  # Trained CNN model files
│   └── chord_cnn_model.h5
│
├── main.py                  # Main Flask application entry point
├── preprocess.py            # Audio feature extraction (CQT, Chroma, etc.)
├── train_model.py           # CNN model training script
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation
└── .gitignore               # Ignored files (venv, mp4, large binaries)

🚀 Setup & Installation

Follow these steps to set up and run the project locally.

1️⃣ Clone the Repository
git clone https://github.com/QhadirJai/Automated-chord-Recognition-prototype.git
cd Automated-chord-Recognition-prototype

2️⃣ Create and Activate a Virtual Environment

Windows:

python -m venv venv
venv\Scripts\activate


macOS / Linux:

python3 -m venv venv
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the Flask Application
python main.py

5️⃣ Open in Browser

Go to:
👉 http://127.0.0.1:5000/

🧩 How It Works

Audio Input:
The user uploads or records a short audio clip of a musical chord.

Preprocessing:
The system converts audio into features using Constant-Q Transform (CQT) and Chroma-STFT.

Prediction:
The CNN model classifies the chord (e.g., A major, C minor, G7).

Output:
The recognized chord is displayed with playback and visual feedback on the web UI.

🧠 Model Summary

Architecture: Convolutional Neural Network (CNN)

Optimizer: Adam

Loss Function: Sparse Categorical Cross-Entropy

Metrics: Accuracy, Precision, Recall, F1-score

Dataset: Guitar Chords V3 (Kaggle)

Train/Test Split: 80/20

📊 Example Results
Metric	Score
Accuracy	99%
Precision	0.98
Recall	0.97
F1 Score	0.975

The CNN model achieved high accuracy in recognizing major and minor chord categories from clean and noisy audio samples.

🖥️ User Interface

Landing Page: Dark neon-themed “Unlock the Music” homepage.

Upload Form: Upload or record an audio file.

Result Page: Displays the predicted chord, confidence level, and playback controls.

🧩 Example Prediction Flow

Upload a file → uploads/song.wav

preprocess.py extracts features.

Model predicts chord → returns label.

Flask renders result in templates/result.html.

🧱 Future Enhancements

Add support for real-time chord progression recognition.

Expand dataset to include complex chords and multiple instruments.

Deploy the system on Hugging Face Spaces or Streamlit Cloud.

Integrate a mobile app for live audio chord recognition.

📄 License

This project is part of the Final Year Project (FYP) submission for
Bachelor of Computer Science (Hons.), Universiti Teknologi MARA (UiTM).
Use of the code and model is permitted for academic and research purposes only.

👨‍💻 Author

Abdul Qhadir Jailani Azhari
📧 Email: qhadirazhari@gmail.com
🌐 GitHub: QhadirJai
