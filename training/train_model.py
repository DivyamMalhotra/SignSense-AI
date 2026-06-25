import os
import json
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_PATH = "dataset/processed"

labels = sorted([
    folder for folder in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, folder))
])

print(f"\nFound {len(labels)} Classes")
print(labels)

label_map = {label: num for num, label in enumerate(labels)}

X = []
y = []

for label in labels:

    folder = os.path.join(DATA_PATH, label)

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            data = np.load(os.path.join(folder, file))

            if len(data) == 63:

                X.append(data)
                y.append(label_map[label])

X = np.array(X, dtype=np.float32)

y = np.array(y)

print("\nDataset Shape:", X.shape)
print("Labels Shape:", y.shape)

y = to_categorical(y, num_classes=len(labels))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)

model = Sequential([

    Dense(256, activation="relu", input_shape=(63,)),
    Dropout(0.30),

    Dense(128, activation="relu"),
    Dropout(0.30),

    Dense(64, activation="relu"),

    Dense(len(labels), activation="softmax")

])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

os.makedirs("models", exist_ok=True)

model.save("models/sign_model.keras")

with open("models/labels.json", "w") as f:
    json.dump(label_map, f, indent=4)

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n==========================")
print("MODEL SAVED SUCCESSFULLY")
print("==========================")
print(f"Test Accuracy: {accuracy:.4f}")
print("\nLabel Map:")
print(label_map)