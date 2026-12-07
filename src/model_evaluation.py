import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)

from data_pipeline import load_data


Path("results").mkdir(exist_ok=True)

# Model configurations
model_configs = {
    "CNN": {
        "path": "models/cnn_final.keras",
        "type": "cnn"
    },

    "MobileNetV2": {
        "path": "models/mobilenet_final.keras",
        "type": "mobilenet"
    }
}

comparison = []

for model_name, config in model_configs.items():

    print(f"\nEvaluating {model_name}...")

    # Load the correct test dataset for each model
    _, _, test_ds = load_data(config["type"])

    # Extract true labels
    y_true = np.concatenate([
        labels.numpy() for images, labels in test_ds
    ]).astype(int)

    # Load model
    model = tf.keras.models.load_model(
        config["path"],
        compile=False
    )

    # Predict
    probabilities = model.predict(
        test_ds,
        verbose=1
    ).ravel()

    y_pred = (probabilities >= 0.5).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    print(f"\n{model_name} Accuracy: {accuracy:.4f}")
    print(f"{model_name} ROC-AUC: {auc:.4f}")

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Uninfected", "Parasitized"],
        digits=4
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    report_path = (
        f"results/{model_name.lower()}_report.txt"
    )

    with open(report_path, "w") as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Uninfected", "Parasitized"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"results/{model_name.lower()}_confusion_matrix.png"
    )

    plt.close()

    comparison.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "ROC_AUC": auc
    })


# Save comparison
comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(comparison_df.to_string(index=False))

# Plot comparison
plt.figure(figsize=(7, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Accuracy"]
)

plt.title("CNN vs MobileNetV2 Accuracy")
plt.ylabel("Test Accuracy")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "results/model_comparison.png"
)

plt.close()

print("\nMODEL EVALUATION COMPLETED!")
