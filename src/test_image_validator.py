from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "best_image_validation.keras"

PARASITIZED_DIR = (
    ROOT / "data" / "malaria_dataset" / "cell_images" / "Parasitized"
)

UNINFECTED_DIR = (
    ROOT / "data" / "malaria_dataset" / "cell_images" / "Uninfected"
)

EXTERNAL_NEGATIVE_DIR = (
    ROOT / "data" / "image_validation" / "not_blood_cell"
)


def prepare_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image, dtype=np.float32)

    tensor = tf.convert_to_tensor(image_array)
    tensor = tf.image.resize_with_pad(tensor, 160, 160)

    # No manual normalization.
    # The model contains its own Rescaling layer.

    return tf.expand_dims(tensor, axis=0)


def test_image(image_path, model):
    image_path = Path(image_path)

    if not image_path.exists():
        print("Image not found:", image_path)
        return None

    tensor = prepare_image(image_path)

    prediction = model.predict(tensor, verbose=0)
    probability = float(np.asarray(prediction).reshape(-1)[0])

    result = (
        "BLOOD CELL"
        if probability >= 0.5
        else "NOT BLOOD CELL"
    )

    print(f"{image_path.name}: {probability:.6f} -> {result}")

    return probability


def test_group(group_name, folder, model):
    print(f"\n{group_name} IMAGES")
    print("-" * 60)

    if not folder.exists():
        print("Folder not found:", folder)
        return

    images = sorted(folder.glob("*.png"))[:10]

    if not images:
        print("No PNG images found.")
        return

    probabilities = []

    for image_path in images:
        probability = test_image(image_path, model)

        if probability is not None:
            probabilities.append(probability)

    if probabilities:
        print(f"\nAverage probability: {np.mean(probabilities):.6f}")
        print(f"Minimum: {np.min(probabilities):.6f}")
        print(f"Maximum: {np.max(probabilities):.6f}")


def main():
    print("=" * 60)
    print("IMAGE VALIDATION MODEL TEST")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print("Model not found:", MODEL_PATH)
        return

    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )

    print("\nModel loaded successfully.")
    print("Output shape:", model.output_shape)

    # Test genuine blood-cell images
    test_group("PARASITIZED", PARASITIZED_DIR, model)
    test_group("UNINFECTED", UNINFECTED_DIR, model)

    # Test unrelated images only once
    print("\nEXTERNAL NEGATIVE IMAGE TEST")
    print("-" * 60)

    test_image(
        EXTERNAL_NEGATIVE_DIR / "other_00005.jpg",
        model
    )

    test_image(
        EXTERNAL_NEGATIVE_DIR / "other_00670.jpg",
        model
    )

    print("\n" + "=" * 60)
    print("IMAGE VALIDATION TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
