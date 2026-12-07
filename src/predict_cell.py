from pathlib import Path
import argparse

import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# Project paths
ROOT = Path(__file__).resolve().parent.parent

CNN_PATH = ROOT / "models" / "best_cnn.keras"
MOBILENET_PATH = ROOT / "models" / "best_mobilenet.keras"


def load_cell_image(image_path):
    """Read and validate one individual cell image."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image. Use a valid image file.")

    height, width = image.shape[:2]

    if height < 20 or width < 20:
        raise ValueError("Image is too small for classification.")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel colour image.")

    # OpenCV BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    print(f"Original image dimensions: {width} x {height}")

    return image


def predict_cnn(image, model):
    """CNN preprocessing: 128x128 and normalization to [0, 1]."""

    resized = cv2.resize(image, (128, 128))

    processed = resized.astype("float32") / 255.0
    processed = np.expand_dims(processed, axis=0)

    probability = float(model.predict(processed, verbose=0)[0][0])

    return probability


def predict_mobilenet(image, model):
    """MobileNetV2 preprocessing: 160x160 and [-1, 1] scaling."""

    resized = cv2.resize(image, (160, 160))

    processed = resized.astype("float32")
    processed = preprocess_input(processed)

    processed = np.expand_dims(processed, axis=0)

    probability = float(model.predict(processed, verbose=0)[0][0])

    return probability


def display_result(model_name, probability):

    # Assumes training label 1 = Parasitized
    if probability >= 0.5:
        prediction = "PARASITIZED"
        confidence = probability * 100
    else:
        prediction = "UNINFECTED"
        confidence = (1 - probability) * 100

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"Prediction:  {prediction}")
    print(f"Confidence:  {confidence:.2f}%")
    print(f"Parasitized probability: {probability * 100:.2f}%")


def main():

    parser = argparse.ArgumentParser(
        description="Individual blood-cell malaria classification"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to one individual blood-cell image"
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "mobilenet", "both"],
        default="both",
        help="Choose the classification model"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print("=" * 55)
    print("INDIVIDUAL BLOOD-CELL MALARIA DETECTION")
    print("=" * 55)

    print(f"Input image: {image_path.name}")

    image = load_cell_image(image_path)

    if args.model in ["cnn", "both"]:

        if not CNN_PATH.exists():
            raise FileNotFoundError(f"CNN model missing: {CNN_PATH}")

        print("\nLoading CNN model...")
        cnn_model = tf.keras.models.load_model(
            CNN_PATH,
            compile=False
        )

        cnn_probability = predict_cnn(image, cnn_model)

        display_result("CNN MODEL", cnn_probability)

    if args.model in ["mobilenet", "both"]:

        if not MOBILENET_PATH.exists():
            raise FileNotFoundError(
                f"MobileNetV2 model missing: {MOBILENET_PATH}"
            )

        print("\nLoading MobileNetV2 model...")
        mobilenet_model = tf.keras.models.load_model(
            MOBILENET_PATH,
            compile=False
        )

        mobilenet_probability = predict_mobilenet(
            image,
            mobilenet_model
        )

        display_result("MOBILENETV2 MODEL", mobilenet_probability)

    print("\n" + "=" * 55)
    print("PREDICTION COMPLETED")
    print("=" * 55)

    print(
        "\nEducational prototype only. "
        "Predictions are not a clinical diagnosis."
    )


if __name__ == "__main__":
    main()
