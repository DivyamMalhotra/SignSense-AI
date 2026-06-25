import cv2
import json
import numpy as np

from collections import deque

from tensorflow.keras.models import load_model

from utils.landmark_extractor import LandmarkExtractor
from utils.sentence_builder import SentenceBuilder
from voice.text_to_speech import speak

# Load Model
model = load_model("models/sign_model.keras")

# Load Labels
with open("models/labels.json", "r") as f:
    label_map = json.load(f)

labels = {v: k for k, v in label_map.items()}

# Initialize
extractor = LandmarkExtractor()
builder = SentenceBuilder()

cap = cv2.VideoCapture(0)

prediction_buffer = deque(maxlen=15)

last_word = ""
stable_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    landmarks = extractor.extract(frame)

    prediction_text = "No Hand Detected"
    confidence_text = ""

    if len(landmarks) == 63:

        data = np.array(landmarks).reshape(1, 63)

        prediction = model.predict(data, verbose=0)

        class_id = np.argmax(prediction)

        confidence = float(np.max(prediction))

        prediction_buffer.append(class_id)

        final_prediction = max(
            set(prediction_buffer),
            key=prediction_buffer.count
        )

        word = labels[final_prediction]

        prediction_text = word
        confidence_text = f"{confidence*100:.2f}%"

        if confidence > 0.90:

            if word == last_word:
                stable_count += 1
            else:
                stable_count = 0
                last_word = word

            # Word add only after being stable
            if stable_count == 20:
                builder.add_word(word)

    sentence = builder.get_sentence()

    cv2.putText(
        frame,
        f"Prediction: {prediction_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence_text}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Sentence: {sentence}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "S = Speak | C = Clear | Q = Quit",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("AI Sign Language Translator", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        if sentence.strip() != "":
            speak(sentence)

    elif key == ord("c"):

        builder.clear()

    elif key == ord("q"):

        break

cap.release()
cv2.destroyAllWindows()