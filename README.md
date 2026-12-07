# 🦠 Malaria Disease Detection Using Deep Learning

An AI-powered malaria detection system that uses **Convolutional Neural Networks (CNN)** and **MobileNetV2** to classify individual blood-cell microscopy images as **Parasitized** or **Uninfected**.

The project also includes an image-validation mechanism that checks whether an uploaded image resembles a blood-cell microscopy image before performing malaria classification. A Streamlit web application provides an interactive interface for image upload and prediction.

---

## 📌 Project Overview

Malaria is a mosquito-borne infectious disease caused by *Plasmodium* parasites. Microscopic examination of blood smears is commonly used to identify malaria parasites in red blood cells.

This project explores deep learning techniques to automate the classification of individual blood-cell images.

The system consists of three main components:

1. **Image Validation:** Checks whether the uploaded image is suitable for blood-cell classification.
2. **Malaria Classification:** Uses CNN and MobileNetV2 to classify the image as Parasitized or Uninfected.
3. **Web Application:** Provides an interactive Streamlit interface for uploading images and viewing predictions.

## 🎯 Project Objectives

- Develop a deep learning-based malaria classification system.
- Classify individual blood-cell images into Parasitized and Uninfected categories.
- Compare the performance of CNN and MobileNetV2 architectures.
- Implement an image-validation gate to reject unrelated images.
- Build a user-friendly web application using Streamlit.
- Evaluate model performance using standard classification metrics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| TensorFlow / Keras | Deep learning and model development |
| CNN | Malaria image classification |
| MobileNetV2 | Transfer learning-based classification |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| OpenCV | Image processing |
| Pillow (PIL) | Image loading and conversion |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| VS Code | Development environment |

## 📂 Dataset

The project uses a malaria blood-cell image dataset containing two classes Downloaded from Kaggle:

| Class | Number of Images |
|---|---:|
| Parasitized | 13,779 |
| Uninfected | 13,779 |
| **Total** | **27,558** |

### Dataset Split

The dataset was divided into training, validation, and testing sets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 19,290 | 70% |
| Validation | 4,134 | 15% |
| Testing | 4,134 | 15% |
| **Total** | **27,558** | **100%** |

Each split maintains a balanced distribution of the two classes.

### Image Validation Dataset

A separate binary image-validation dataset is used to distinguish blood-cell microscopy images from unrelated images.

The labels are:

- `0` – Not Blood Cell
- `1` – Blood Cell

This validation stage helps prevent unrelated images from being passed directly to the malaria classification models.

## 🧠 Deep Learning Models

### 1. Convolutional Neural Network (CNN)

A custom CNN architecture was developed for malaria image classification.

**Model configuration:**

- Input image size: 128 × 128 pixels
- Three convolutional blocks
- Filters: 32, 64, and 128
- Global Average Pooling
- Dropout regularization
- Fully connected layer with 64 neurons
- Sigmoid output layer
- Binary classification

### 2. MobileNetV2

MobileNetV2 was implemented using transfer learning.

**Model configuration:**

- Input image size: 160 × 160 pixels
- Pretrained MobileNetV2 base
- Frozen base layers during initial training
- Global Average Pooling
- Dropout regularization
- Dense layer with 128 neurons
- Sigmoid output layer
- Binary classification

MobileNetV2 provides an alternative architecture for comparing classification performance.

### 3. Blood-Cell Image Validation Model

A separate MobileNetV2-based model was developed to validate uploaded images.

**Model configuration:**

- Input image size: 160 × 160 pixels
- MobileNetV2-based feature extraction
- Global Average Pooling
- Dropout regularization
- Dense layer with 128 neurons
- Sigmoid output layer
- Binary classification: Blood Cell / Not Blood Cell

The validation model includes its own image-rescaling layer. Therefore, its input preprocessing must not apply a second manual normalization step.

## 📊 Model Performance

The following results were obtained during evaluation on the held-out test dataset.

### CNN Results

| Metric | Score |
|---|---:|
| Accuracy | 95.48% |
| Loss | 0.1351 |
| Precision | 97.00% |
| Recall | 93.86% |
| ROC-AUC | 0.9877 |

### MobileNetV2 Results

| Metric | Score |
|---|---:|
| Accuracy | 94.58% |
| Loss | 0.1624 |
| Precision | 94.71% |
| Recall | 94.44% |
| ROC-AUC | 0.9832 |

### Model Comparison

| Metric | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | **95.48%** | 94.58% |
| Precision | **97.00%** | 94.71% |
| Recall | 93.86% | **94.44%** |
| ROC-AUC | **0.9877** | 0.9832 |

The CNN achieved higher test accuracy, precision, and ROC-AUC, while MobileNetV2 achieved slightly higher recall.

These results represent performance on the project's held-out test dataset and do not establish clinical accuracy or performance on all microscopy image sources.

## 🔄 System Workflow

1. User opens the Streamlit application.
2. User uploads an individual blood-cell microscopy image.
3. The application loads and preprocesses the uploaded image.
4. The image-validation model checks whether the image resembles a blood-cell image.
5. If the image is rejected, the application displays an appropriate message.
6. If the image passes validation, the selected malaria classification model processes it.
7. The application displays the predicted class and confidence.
8. Users can select CNN, MobileNetV2, or compare both models.

## 🏗️ Project Structure

```text
Malaria_Detection/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── malaria_dataset/
│   │   └── cell_images/
│   │       ├── Parasitized/
│   │       └── Uninfected/
│   │
│   ├── image_validation/
│   │   ├── blood_cell/
│   │   └── not_blood_cell/
│   │
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
│   ├── best_cnn.keras
│   ├── cnn_final.keras
│   ├── best_mobilenet.keras
│   ├── mobilenet_final.keras
│   ├── best_image_validation.keras
│   └── image_validation_final.keras
│
├── results/
│
├── src/
│   ├── cnn_model.py
│   ├── mobilenet_model.py
│   ├── image_validation_model.py
│   ├── data_pipeline.py
│   ├── data_preprocessing.py
│   ├── image_validation_preprocessing.py
│   ├── train_cnn.py
│   ├── train_mobilenet.py
│   ├── train_image_validation.py
│   ├── model_evaluation.py
│   ├── evaluate_image_validation.py
│   ├── validate_image_dataset.py
│   ├── test_image_validator.py
│   ├── predict_cell.py
│   └── eda.py
│
├── requirements.txt
├── check_dataset.py
├── test_environment.py
└── README.md
```

*Note: The structure above represents the main project files. Additional generated reports, plots, or result files may be present inside `results/`.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Visual Studio Code
- Git (optional, for cloning the repository)
- Recommended: 8 GB RAM or more
- Windows, Linux, or macOS

### Step 1: Clone the Repository

```bash
git clone https://github.com/kirfu786/Malaria_Detection_System.git
```

Alternatively, download the project and open its folder in VS Code.

### Step 2: Navigate to the Project

```bash
cd Malaria_Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Verify the Environment

```bash
python test_environment.py
```

## ▶️ Running the Application

After installing the dependencies and ensuring the trained model files are available inside the `models/` directory, execute:

```bash
streamlit run app/streamlit_app.py
```

The Streamlit application will start and provide a local URL in the terminal.

Open the displayed URL in your web browser.

### Using the Application

1. Upload an individual blood-cell microscopy image.
2. Select the classification option:
   - Compare Both Models
   - CNN
   - MobileNetV2
3. Allow the image-validation stage to check the uploaded image.
4. View the malaria classification result.
5. Review the confidence scores.

## 🧪 Testing and Evaluation

The project includes scripts for model development, image validation, and evaluation.

| Script | Purpose |
|---|---|
| `eda.py` | Exploratory Data Analysis |
| `data_preprocessing.py` | Prepare malaria dataset splits |
| `image_validation_preprocessing.py` | Prepare image-validation splits |
| `train_cnn.py` | Train the CNN model |
| `train_mobilenet.py` | Train the MobileNetV2 model |
| `train_image_validation.py` | Train the image-validation model |
| `model_evaluation.py` | Evaluate malaria classification models |
| `evaluate_image_validation.py` | Evaluate the image-validation model |
| `test_image_validator.py` | Test image-validation predictions |
| `predict_cell.py` | Run standalone malaria classification |

Example standalone prediction:

```powershell
python src/predict_cell.py --image "data/malaria_dataset/cell_images/Parasitized/C100P61Thin_F_IMG_20150918_144104_cell_171.png" --model both
```

Available model options:

- `cnn`
- `mobilenet`
- `both`

**Important:** The standalone prediction script performs malaria classification but does not apply the separate blood-cell image-validation gate. Use the Streamlit application for the complete validation-and-classification workflow.

## 💾 Saved Models

The trained models are saved in the `models/` directory.

| Model File | Description |
|---|---|
| `best_cnn.keras` | Best CNN checkpoint |
| `cnn_final.keras` | Final CNN model |
| `best_mobilenet.keras` | Best MobileNetV2 checkpoint |
| `mobilenet_final.keras` | Final MobileNetV2 model |
| `best_image_validation.keras` | Best image-validation checkpoint |
| `image_validation_final.keras` | Final image-validation model |

The application uses the saved models for inference, so model training is not required every time the application is started.

## ✨ Key Features

- Automated malaria classification using deep learning.
- Two classification architectures: CNN and MobileNetV2.
- Binary classification of Parasitized and Uninfected blood cells.
- Separate blood-cell image-validation stage.
- Rejection of tested unrelated images.
- Interactive Streamlit application.
- Model comparison functionality.
- Prediction confidence display.
- Saved models for faster inference.
- Modular project structure for future improvements.

## 🚀 Future Enhancements

- Evaluate the system on larger and more diverse independent microscopy datasets.
- Improve image validation across different microscopes, staining methods, and image sources.
- Explore fine-tuning pretrained models.
- Add explainable AI techniques such as Grad-CAM.
- Optimize model inference speed.
- Deploy the application to a cloud platform.
- Conduct rigorous external validation before considering any real-world medical use.

## ⚠️ Limitations and Disclaimer

This project is developed for **educational and research purposes only**.

- It is a prototype and not a clinically validated diagnostic tool.
- Predictions may be incorrect.
- Performance on the held-out dataset does not guarantee performance on images from other sources.
- The image-validation model has limited external testing and may not reject every unrelated image or accept every valid blood-cell image.
- The application must not be used as a substitute for professional medical examination, laboratory testing, or advice from qualified healthcare professionals.

## 👨‍💻 Author

**Irfan Ahemed**

B.Tech – Artificial Intelligence and Data Science

**Project:** Malaria Disease Detection Using Deep Learning

**Areas of Interest:** Artificial Intelligence, Machine Learning, Deep Learning, Computer Vision, and Data Science.

---

## ⭐ Acknowledgements

Thanks to the open-source Python and deep learning communities for providing the tools and frameworks used in this project, including TensorFlow, Keras, OpenCV, NumPy, Pandas, Scikit-learn, and Streamlit.

---

*If you find this project useful, consider giving the repository a star ⭐.*
