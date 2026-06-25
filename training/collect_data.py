import os
import cv2
import numpy as np
from utils.landmark_extractor import LandmarkExtractor

TOTAL_SAMPLES = 200
SAVE_EVERY = 5         # Save every 3rd valid frame

label = input("Enter sign label: ").strip().lower()

save_dir = f"dataset/processed/{label}"
os.makedirs(save_dir, exist_ok=True)

extractor = LandmarkExtractor()

cap = cv2.VideoCapture(0)

count = 0
frame_count = 0

print("\nGet ready...")
print("Keep the gesture stable and slowly change position/angle.")
print("Press Q anytime to quit.\n")

while count < TOTAL_SAMPLES:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    landmarks = extractor.extract(frame)

    if len(landmarks) == 63:

        frame_count += 1

        if frame_count % SAVE_EVERY == 0:

            np.save(
                os.path.join(save_dir, f"{count}.npy"),
                np.array(landmarks)
            )

            count += 1

    cv2.putText(
        frame,
        f"Label : {label}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Collected : {count}/{TOTAL_SAMPLES}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,0),
        2
    )

    cv2.putText(
        frame,
        "Move hand slowly around camera",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,255),
        2
    )

    cv2.imshow("Collect Data", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nCollected {count} samples for '{label}'")