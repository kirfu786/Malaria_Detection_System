import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from image_validation_model import build_image_validation_model

# Configuration
IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 15

OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load CSV files
train_df = pd.read_csv(
    "data/splits/image_validation_train.csv"
)

val_df = pd.read_csv(
    "data/splits/image_validation_validation.csv"
)

test_df = pd.read_csv(
    "data/splits/image_validation_test.csv"
)

print("=" * 55)
print("IMAGE VALIDATION MODEL TRAINING")
print("=" * 55)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))


# Image loading function
def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Preserve aspect ratio and pad remaining area
    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    label = tf.cast(label, tf.float32)

    return image, label


# Create TensorFlow dataset
def create_dataset(df, training=False):

    paths = df["image_path"].values
    labels = df["label"].values.astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=42
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)


# Calculate class weights
classes = np.array([0, 1])

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"].values
)

class_weight_dict = {
    int(label): float(weight)
    for label, weight in zip(classes, class_weights)
}

print("\nClass weights:")
print(class_weight_dict)

# Build model
model = build_image_validation_model()

model.summary()


# Training callbacks
callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(OUTPUT_DIR / "best_image_validation.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]


# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks
)


# Save final model
model.save(
    OUTPUT_DIR / "image_validation_final.keras"
)

print("\nTraining completed!")

# Evaluate on the test set
print("\nEvaluating on test dataset...")

test_results = model.evaluate(
    test_ds,
    return_dict=True
)

print("\nTEST RESULTS")

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")

print("\nModels saved inside:", OUTPUT_DIR)
print("=" * 55)
