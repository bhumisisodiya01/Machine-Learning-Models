# ============================================================
# EXPERIMENT 4/5 - Disease Detection Using CNN
# Chest X-Ray Classification: NORMAL vs PNEUMONIA
#
# Put this file in the SAME folder as:
#     pneumonia_small.zip
#
# Then run:
#     python cnn_pneumonia_exp4.py
#
# The program will:
# 1. Extract the ZIP file automatically
# 2. Load train/val/test images
# 3. Build the required CNN
# 4. Train for 10 epochs
# 5. Print Accuracy, Precision, Recall and F1-score
# 6. Display/save the confusion matrix
# 7. Save accuracy and loss graphs
# 8. Save the trained model
# ============================================================

import os
import zipfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
SEED = 42

# Folder containing this Python file
ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "pneumonia_small.zip"
EXTRACT_FOLDER = ROOT / "dataset_extracted"
OUTPUT_FOLDER = ROOT / "cnn_outputs"

OUTPUT_FOLDER.mkdir(exist_ok=True)

print("\n============================================")
print("   CNN CHEST X-RAY DISEASE CLASSIFIER")
print("============================================\n")

# ------------------------------------------------------------
# 2. EXTRACT DATASET AUTOMATICALLY
# ------------------------------------------------------------
if not ZIP_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {ZIP_PATH.name}.\n"
        "Make sure pneumonia_small.zip is in the same folder as this Python file."
    )

DATASET_ROOT = EXTRACT_FOLDER / "pneumonia_small"

if not DATASET_ROOT.exists():
    print("Extracting dataset...")
    EXTRACT_FOLDER.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_FOLDER)
    print("Dataset extracted successfully.\n")
else:
    print("Dataset already extracted. Skipping extraction.\n")

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if not folder.exists():
        raise FileNotFoundError(f"Required folder not found: {folder}")

print("Dataset folders:")
print("Train      :", TRAIN_DIR)
print("Validation :", VAL_DIR)
print("Test       :", TEST_DIR)

# ------------------------------------------------------------
# 3. LOAD DATA
# ------------------------------------------------------------
# X-ray images are loaded as grayscale to keep the model simple.
train_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True,
    seed=SEED,
)

val_data = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
)

print("\nClass mapping:", train_data.class_indices)
print("Training images :", train_data.samples)
print("Validation images:", val_data.samples)
print("Test images     :", test_data.samples)

# ------------------------------------------------------------
# 4. BUILD CNN MODEL
# ------------------------------------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 1)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

print("\n================ MODEL SUMMARY ================")
model.summary()

# ------------------------------------------------------------
# 5. TRAIN MODEL
# ------------------------------------------------------------
print("\n================ TRAINING STARTED ================\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    verbose=1,
)

# ------------------------------------------------------------
# 6. TEST EVALUATION
# ------------------------------------------------------------
print("\n================ TEST EVALUATION ================")

test_loss, test_accuracy = model.evaluate(test_data, verbose=1)

# Probability predictions
pred_prob = model.predict(test_data, verbose=1).ravel()
pred_labels = (pred_prob >= 0.5).astype(int)
true_labels = test_data.classes

accuracy = accuracy_score(true_labels, pred_labels)
precision = precision_score(true_labels, pred_labels, zero_division=0)
recall = recall_score(true_labels, pred_labels, zero_division=0)
f1 = f1_score(true_labels, pred_labels, zero_division=0)

print("\n--------------------------------------------")
print(f"Accuracy              : {accuracy * 100:.2f}%")
print(f"Precision (Pneumonia) : {precision * 100:.2f}%")
print(f"Recall (Pneumonia)    : {recall * 100:.2f}%")
print(f"F1-Score              : {f1 * 100:.2f}%")
print("--------------------------------------------\n")

print("Classification Report:")
print(
    classification_report(
        true_labels,
        pred_labels,
        target_names=["NORMAL", "PNEUMONIA"],
        zero_division=0,
    )
)

# ------------------------------------------------------------
# 7. CONFUSION MATRIX
# ------------------------------------------------------------
cm = confusion_matrix(true_labels, pred_labels)
print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["NORMAL", "PNEUMONIA"])
plt.yticks([0, 1], ["NORMAL", "PNEUMONIA"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)

plt.tight_layout()
cm_path = OUTPUT_FOLDER / "confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.show()

# ------------------------------------------------------------
# 8. ACCURACY GRAPH
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
accuracy_path = OUTPUT_FOLDER / "accuracy_curve.png"
plt.savefig(accuracy_path, dpi=300)
plt.show()

# ------------------------------------------------------------
# 9. LOSS GRAPH
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
loss_path = OUTPUT_FOLDER / "loss_curve.png"
plt.savefig(loss_path, dpi=300)
plt.show()

# ------------------------------------------------------------
# 10. SAVE MODEL
# ------------------------------------------------------------
model_path = OUTPUT_FOLDER / "pneumonia_cnn_model.keras"
model.save(model_path)

# ------------------------------------------------------------
# 11. SAVE RESULTS TO TEXT FILE
# ------------------------------------------------------------
results_path = OUTPUT_FOLDER / "results.txt"
with open(results_path, "w", encoding="utf-8") as f:
    f.write("CNN Chest X-Ray Classification Results\n")
    f.write("=======================================\n\n")
    f.write(f"Image size: {IMAGE_SIZE}\n")
    f.write(f"Filters: 32, 64\n")
    f.write(f"Kernel size: 3x3\n")
    f.write(f"Learning rate: {LEARNING_RATE}\n")
    f.write(f"Batch size: {BATCH_SIZE}\n")
    f.write(f"Epochs: {EPOCHS}\n\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Precision (Pneumonia): {precision * 100:.2f}%\n")
    f.write(f"Recall (Pneumonia): {recall * 100:.2f}%\n")
    f.write(f"F1-Score: {f1 * 100:.2f}%\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))

print("\n================ DONE ================")
print("Results saved in:", OUTPUT_FOLDER)
print("Model saved as   :", model_path.name)
print("======================================")
