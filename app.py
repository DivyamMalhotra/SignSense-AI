from flask import Flask, render_template, Response, jsonify

import cv2
import json
import numpy as np

from tensorflow.keras.models import load_model

from utils.landmark_extractor import LandmarkExtractor
from utils.sentence_builder import SentenceBuilder
from voice.text_to_speech import speak

app = Flask(__name__)

# -------------------------
# Load Model
# -------------------------

model = load_model("models/sign_model.keras")

with open("models/labels.json", "r") as f:
    label_map = json.load(f)

labels = {v: k for k, v in label_map.items()}

extractor = LandmarkExtractor()
builder = SentenceBuilder()

camera = cv2.VideoCapture(0)

current_prediction = "None"
current_confidence = 0
words_detected = 0


def generate_frames():

    global current_prediction
    global current_confidence
    global words_detected

    while True:

        success, frame = camera.read()

        if not success:
            break

        landmarks = extractor.extract(frame)

        if len(landmarks) == 63:

            data = np.array(landmarks).reshape(1, 63)

            prediction = model.predict(data, verbose=0)

            class_id = int(np.argmax(prediction))

            confidence = float(np.max(prediction))

            if confidence > 0.85:

                word = labels[class_id]

                current_prediction = word
                current_confidence = round(confidence * 100, 2)

                builder.add_word(word)

                words_detected = len(builder.words)

                cv2.putText(
                    frame,
                    f"{word} ({current_confidence}%)",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        ret, buffer = cv2.imencode(".jpg", frame)

        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame +
            b"\r\n"
        )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/prediction")
def prediction():

    return jsonify({
        "prediction": current_prediction,
        "confidence": current_confidence,
        "sentence": builder.get_sentence(),
        "words": words_detected
    })


@app.route("/speak", methods=["POST"])
def speak_sentence():

    sentence = builder.get_sentence()

    if sentence.strip():
        speak(sentence)

    return jsonify({"status": "success"})


@app.route("/clear", methods=["POST"])
def clear_sentence():

    global words_detected

    builder.clear()
    words_detected = 0

    return jsonify({"status": "success"})


if __name__ == "__main__":
    app.run(debug=True)