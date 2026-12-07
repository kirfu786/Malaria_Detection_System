import tensorflow as tf
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score
)

# Configuration
IMG_SIZE = 160
BATCH_SIZE = 32

MODEL_PATH = "models/best_image_validation.keras"
TEST_CSV = "data/splits/image_validation_test.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Load test dataset
test_df = pd.read_csv(TEST_CSV)

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    return image, tf.cast(label, tf.float32)


test_ds = tf.data.Dataset.from_tensor_slices(
    (
        test_df["image_path"].values,
        test_df["label"].values.astype("float32")
    )
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# Predict
probabilities = model.predict(test_ds).ravel()

y_true = test_df["label"].values

# Threshold
y_pred = (probabilities >= 0.5).astype(int)

# Classification report
print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Not Blood Cell", "Blood Cell"],
    zero_division=0
)

print(report)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Blood Cell", "Blood Cell"],
    yticklabels=["Not Blood Cell", "Blood Cell"]
)

plt.title("Image Validation Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "image_validation_confusion_matrix.png",
    dpi=300
)

plt.show()

# Save classification report
with open(
    RESULTS_DIR / "image_validation_report.txt",
    "w"
) as file:
    file.write(report)

# Save predictions
prediction_df = test_df.copy()

prediction_df["probability_blood_cell"] = probabilities
prediction_df["predicted_label"] = y_pred

prediction_df.to_csv(
    RESULTS_DIR / "image_validation_predictions.csv",
    index=False
)

print("\nAccuracy:", accuracy_score(y_true, y_pred))
print("ROC-AUC:", roc_auc_score(y_true, probabilities))

print("\nResults saved inside results/")
