import tensorflow as tf
from pathlib import Path

from data_pipeline import load_data
from mobilenet_model import build_mobilenet_model


# Create folders
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Load MobileNetV2 datasets
print("Loading MobileNetV2 datasets...")

train_ds, val_ds, test_ds = load_data("mobilenet")

# Build model
print("\nBuilding MobileNetV2...")

model = build_mobilenet_model()

# Training callbacks
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_mobilenet.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.5,
        min_lr=0.000001
    )
]

# Train model
print("\nStarting MobileNetV2 training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)

# Save final model
model.save("models/mobilenet_final.keras")

print("\nMOBILENETV2 TRAINING COMPLETED!")

# Evaluate using test dataset
print("\nEvaluating MobileNetV2...")

test_results = model.evaluate(
    test_ds,
    return_dict=True
)

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")
