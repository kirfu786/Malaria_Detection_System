import tensorflow as tf
import pandas as pd
from pathlib import Path

# Dataset paths
SPLIT_PATH = Path("data/splits")

BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


def load_data(model_type="cnn"):

    # Select image size and preprocessing
    if model_type == "cnn":
        image_size = (128, 128)
        preprocessing = "cnn"

    elif model_type == "mobilenet":
        image_size = (160, 160)
        preprocessing = "mobilenet"

    else:
        raise ValueError("Use cnn or mobilenet")

    # Read CSV files
    train_df = pd.read_csv(SPLIT_PATH / "train.csv")
    val_df = pd.read_csv(SPLIT_PATH / "validation.csv")
    test_df = pd.read_csv(SPLIT_PATH / "test.csv")

    # Image augmentation (training only)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1)
    ])

    def preprocess_image(image_path, label):

        image = tf.io.read_file(image_path)

        image = tf.image.decode_png(
            image,
            channels=3
        )

        image = tf.image.resize(
            image,
            image_size
        )

        image = tf.cast(image, tf.float32)

        if preprocessing == "cnn":
            image = image / 255.0

        else:
            image = tf.keras.applications.mobilenet_v2.preprocess_input(
                image
            )

        label = tf.cast(label, tf.float32)

        return image, label

    def create_dataset(df, training=False):

        paths = df["image_path"].values
        labels = df["label"].values

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        if training:
            dataset = dataset.shuffle(
                buffer_size=len(df),
                reshuffle_each_iteration=True
            )

        dataset = dataset.map(
            preprocess_image,
            num_parallel_calls=AUTOTUNE
        )

        if training:
            dataset = dataset.map(
                lambda x, y: (augmentation(x, training=True), y),
                num_parallel_calls=AUTOTUNE
            )

        dataset = dataset.batch(BATCH_SIZE)
        dataset = dataset.prefetch(AUTOTUNE)

        return dataset

    train_dataset = create_dataset(train_df, training=True)
    val_dataset = create_dataset(val_df)
    test_dataset = create_dataset(test_df)

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":

    print("Testing CNN data pipeline...")

    train_ds, val_ds, test_ds = load_data("cnn")

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Minimum pixel value:", tf.reduce_min(images).numpy())
        print("Maximum pixel value:", tf.reduce_max(images).numpy())

    print("\nTraining batches:", tf.data.experimental.cardinality(train_ds).numpy())
    print("Validation batches:", tf.data.experimental.cardinality(val_ds).numpy())
    print("Testing batches:", tf.data.experimental.cardinality(test_ds).numpy())

    print("\nDATA PIPELINE TEST COMPLETED!")
