let audioChunks = [];
let recorder, audioBlob, audioURL;

const recordButton = document.getElementById('recordButton');
const stopButton = document.getElementById('stopButton');
const playButton = document.getElementById('playButton');
const predictButton = document.getElementById('predictButton');
const predictionText = document.getElementById('prediction');

recordButton.addEventListener('click', async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        recorder = new MediaRecorder(stream);

        audioChunks = [];
        recorder.ondataavailable = (e) => audioChunks.push(e.data);

        recorder.start();
        recordButton.disabled = true;
        stopButton.disabled = false;
        predictionText.textContent = "Recording...";
    } catch (error) {
        predictionText.textContent = `Error: Unable to access microphone. ${error.message}`;
    }
});

stopButton.addEventListener('click', () => {
    recorder.stop();
    recorder.onstop = () => {
        audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
        audioURL = URL.createObjectURL(audioBlob);

        stopButton.disabled = true;
        playButton.disabled = false;
        predictButton.disabled = false;
        predictionText.textContent = "Recording stopped. You can play or predict now.";
    };
});

playButton.addEventListener('click', () => {
    const audio = new Audio(audioURL);
    audio.play();
});

predictButton.addEventListener('click', async () => {
    const formData = new FormData();
    formData.append('file', audioBlob, 'recording.wav'); // Key must be 'file'

    predictionText.textContent = "Predicting...";

    try {
        const response = await fetch('/predict', { method: 'POST', body: formData });
        const result = await response.json();

        if (response.ok) {
            predictionText.textContent = `Predicted Chord: ${result.predicted_chord}`;
        } else {
            predictionText.textContent = `Error: ${result.error}`;
        }
    } catch (error) {
        predictionText.textContent = `Error: ${error.message}`;
    }
});

