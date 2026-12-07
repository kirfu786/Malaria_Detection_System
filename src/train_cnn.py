import tensorflow as tf
from pathlib import Path

from data_pipeline import load_data
from cnn_model import build_cnn_model


# Create required folders
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Load datasets
print("Loading datasets...")

train_ds, val_ds, test_ds = load_data("cnn")

# Build CNN
print("\nBuilding CNN model...")

model = build_cnn_model()

# Callbacks
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_cnn.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.5,
        min_lr=0.00001
    )
]

# Train model
print("\nStarting CNN training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks
)

# Save final model
model.save("models/cnn_final.keras")

print("\nCNN TRAINING COMPLETED!")

# Evaluate on test dataset
print("\nEvaluating CNN model...")

test_results = model.evaluate(test_ds, return_dict=True)

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")
