from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CNN_PATH = ROOT / "models" / "best_cnn.keras"
MOBILENET_PATH = ROOT / "models" / "best_mobilenet.keras"
IMAGE_VALIDATION_PATH = (
    ROOT / "models" / "best_image_validation.keras"
)
CLASS_NAMES = {
    0: "Uninfected",
    1: "Parasitized"
}


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Malaria Detection System",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_cnn():
    if not CNN_PATH.exists():
        raise FileNotFoundError(f"CNN model not found: {CNN_PATH}")

    return tf.keras.models.load_model(
        CNN_PATH,
        compile=False
    )


@st.cache_resource
def load_mobilenet():
    if not MOBILENET_PATH.exists():
        raise FileNotFoundError(
            f"MobileNetV2 model not found: {MOBILENET_PATH}"
        )

    return tf.keras.models.load_model(
        MOBILENET_PATH,
        compile=False
    )

@st.cache_resource
def load_image_validator():

    if not IMAGE_VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Image validation model not found: "
            f"{IMAGE_VALIDATION_PATH}"
        )

    return tf.keras.models.load_model(
        IMAGE_VALIDATION_PATH,
        compile=False
    )


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    height, width = image_array.shape[:2]

    if width < 20 or height < 20:
        raise ValueError("Image dimensions are too small.")

    return image, image_array

def validate_blood_cell(image_array, model):
    image_tensor = tf.convert_to_tensor(
        image_array, dtype=tf.float32
    )

    image_tensor = tf.image.resize_with_pad(
        image_tensor, 160, 160
    )

    # Do not normalize manually.
    # The validation model handles rescaling internally.

    image_tensor = tf.expand_dims(image_tensor, axis=0)

    probability = float(
        model.predict(image_tensor, verbose=0).reshape(-1)[0]
    )

    return probability

# --------------------------------------------------
# CNN PREDICTION
# --------------------------------------------------

def predict_cnn(image_array, model):

    resized = cv2.resize(
        image_array,
        (128, 128)
    )

    processed = resized.astype("float32") / 255.0

    processed = np.expand_dims(
        processed,
        axis=0
    )

    probability = float(
        model.predict(processed, verbose=0).reshape(-1)[0]
    )

    return probability


# --------------------------------------------------
# MOBILENETV2 PREDICTION
# --------------------------------------------------

def predict_mobilenet(image_array, model):

    resized = cv2.resize(
        image_array,
        (160, 160)
    )

    processed = resized.astype("float32")

    processed = preprocess_input(processed)

    processed = np.expand_dims(
        processed,
        axis=0
    )

    probability = float(
        model.predict(processed, verbose=0).reshape(-1)[0]
    )

    return probability


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def display_result(model_name, probability):

    if probability >= 0.5:
        prediction = "Parasitized"
        confidence = probability * 100
    else:
        prediction = "Uninfected"
        confidence = (1 - probability) * 100

    st.subheader(model_name)

    if prediction == "Parasitized":
        st.error("Prediction: PARASITIZED")
    else:
        st.success("Prediction: UNINFECTED")

    st.metric(
        "Prediction confidence",
        f"{confidence:.2f}%"
    )

    st.metric(
        "Parasitized probability",
        f"{probability * 100:.2f}%"
    )

    return prediction, confidence


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    st.title("🔬 Malaria Disease Detection System")

    st.write(
        "Upload an individual blood-cell microscopy image "
        "to classify it using deep learning."
    )

    st.info(
        "This application is designed for individual cell images, "
        "not complete blood-smear images."
    )

    st.divider()

    # Sidebar
    st.sidebar.header("Model Configuration")

    selected_model = st.sidebar.selectbox(
        "Choose classification model",
        [
            "Compare Both Models",
            "CNN",
            "MobileNetV2"
        ]
    )

    st.sidebar.markdown("---")

    st.sidebar.write("**CNN input size:** 128 × 128")
    st.sidebar.write("**MobileNetV2 input size:** 160 × 160")

    # Upload image
    st.subheader("Upload Blood-Cell Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Upload one individual blood-cell image."
    )

    if uploaded_file is None:

        st.info("Please upload an individual blood-cell image.")

        st.markdown(
            """
            **Supported formats:** JPG, JPEG, PNG

            **Available models:** CNN and MobileNetV2
            """
        )

        return

    try:

        image, image_array = prepare_image(uploaded_file)

        # Display uploaded image
        st.subheader("Uploaded Image")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(
                image,
                caption="Uploaded blood-cell image",
                use_container_width=True
            )

        with col2:

            st.write("**Image information**")

            st.write(f"Filename: {uploaded_file.name}")

            st.write(f"Width: {image.width} pixels")

            st.write(f"Height: {image.height} pixels")

            st.write(f"Format: {image.format or 'Unknown'}")

        st.divider()

        # Run prediction
        if st.button(
            "Validate Image and Predict Malaria",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Checking uploaded image..."):

                # First: validate the image
                validator = load_image_validator()

                blood_cell_probability = validate_blood_cell(
                    image_array,
                    validator
                )

            st.subheader("Image Validation")

            st.metric(
                "Blood-cell probability",
                f"{blood_cell_probability * 100:.2f}%"
            )

            # Reject unrelated images
            if blood_cell_probability < 0.5:

                st.error(
                    "Invalid Input: This image was not recognized "
                    "as a suitable individual blood-cell image."
                )

                st.warning(
                    "Please upload an individual blood-cell "
                    "microscopy image."
                )

                return

            st.success(
                "Image passed the blood-cell suitability check."
            )

            st.divider()

            # Second: run malaria classification
            with st.spinner("Running malaria classification..."):

                results = {}

                if selected_model in [
                    "Compare Both Models",
                    "CNN"
                ]:

                    cnn_model = load_cnn()

                    results["CNN"] = predict_cnn(
                        image_array,
                        cnn_model
                    )

                if selected_model in [
                    "Compare Both Models",
                    "MobileNetV2"
                ]:

                    mobilenet_model = load_mobilenet()

                    results["MobileNetV2"] = predict_mobilenet(
                        image_array,
                        mobilenet_model
                    )

            st.subheader("Malaria Classification Results")

            if len(results) == 2:

                col1, col2 = st.columns(2)

                with col1:
                    cnn_result = display_result(
                        "CNN Model",
                        results["CNN"]
                    )

                with col2:
                    mobilenet_result = display_result(
                        "MobileNetV2 Model",
                        results["MobileNetV2"]
                    )

                if cnn_result[0] == mobilenet_result[0]:

                    st.success(
                        f"Both models agree: {cnn_result[0]}"
                    )

                else:

                    st.warning(
                        "The models disagree. Further review is required."
                    )

            else:

                model_name, probability = next(iter(results.items()))

                display_result(
                    model_name,
                    probability
                )

            st.divider()

            st.caption(
                "Confidence scores are model outputs, "
                "not guarantees of correctness."
            )

    except Exception as error:

        st.error(f"Unable to process image: {error}")

    st.divider()

    st.warning(
        "Educational research prototype only. "
        "This system is not clinically validated and must not "
        "be used for medical diagnosis or treatment decisions."
    )

    st.caption(
        "Developed using CNN and MobileNetV2 deep learning models."
    )


if __name__ == "__main__":
    main()
