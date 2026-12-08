
# Marine Animal Species Recognition

A Deep Learning-based image classification project that identifies marine animal species from images using Multilayer Perceptron (MLP) and Convolutional Neural Network (CNN) architectures.

## Project Overview

Marine Animal Species Recognition aims to classify images of marine animals into 23 different categories using deep learning techniques.

The project includes dataset preprocessing, model development, training, evaluation, and an interactive Streamlit application for image-based species recognition.

## Features

- Classification of 23 marine animal categories
- Image preprocessing and augmentation
- MLP model implementation
- CNN model implementation
- Model training and evaluation
- Confusion matrix visualization
- Classification reports and performance metrics
- Interactive Streamlit web application
- Model performance comparison

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Development Environment | PyCharm |
| Version Control | Git, GitHub |

## Dataset Information

The project uses a Marine Animal Dataset containing images belonging to 23 classes.

### Species Categories

1. Clams
2. Corals
3. Crabs
4. Dolphin
5. Eel
6. Fish
7. Jelly Fish
8. Lobster
9. Nudibranchs
10. Octopus
11. Otter
12. Penguin
13. Puffers
14. Sea Rays
15. Sea Urchins
16. Seahorse
17. Seal
18. Sharks
19. Shrimp
20. Squid
21. Starfish
22. Turtle_Tortoise
23. Whale

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 9,597 |
| Validation | 2,057 |
| Testing | 2,057 |
| **Total** | **13,711** |

### Image Preprocessing

- Resize images to 128 × 128 pixels.
- Convert images into PyTorch tensors.
- Normalize image values.
- Apply data augmentation to training images.

## Deep Learning Models

### 1. Multilayer Perceptron (MLP)

A fully connected neural network used as the initial image classification model.

**Test Accuracy:** 22.41%

### 2. Convolutional Neural Network (CNN)

A CNN architecture designed to extract spatial features from images using convolutional and max-pooling layers.

**Test Accuracy:** 39.33%

### Model Performance Comparison

| Metric | MLP | CNN |
|---|---:|---:|
| Test Accuracy | 22.41% | 39.33% |

The CNN achieved higher test accuracy than the MLP on the same classification task.

## CNN Evaluation Results

| Metric | Result |
|---|---:|
| Test Accuracy | 39.33% |
| Test Loss | 1.9882 |
| Weighted Precision | 0.3852 |
| Weighted Recall | 0.3933 |
| Weighted F1-score | 0.3595 |
| Test Images | 2,057 |

## Project Structure

```text
Marine-Animal-Species-Recognition/
│
├── dataset/
│   └── Marine_Animal_Dataset/
│
├── models/
│   ├── mlp_model.pth
│   └── cnn_model.pth
│
├── outputs/
│   ├── cnn_confusion_matrix.png
│   ├── cnn_classification_report.csv
│   ├── cnn_test_metrics.json
│   └── cnn_test_predictions.csv
│
├── src/
│   ├── mlp_model.py
│   ├── train_mlp.py
│   ├── test_mlp.py
│   ├── cnn_model.py
│   ├── train_cnn.py
│   └── test_cnn.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/PrasanthKumarCodes/Marine-Animal-Species-Recognition.git
```

### 2. Navigate to the Project Directory

```bash
cd Marine-Animal-Species-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Train MLP Model

```bash
python -m src.train_mlp
```

### Evaluate MLP Model

```bash
python -m src.test_mlp
```

### Train CNN Model

```bash
python -m src.train_cnn
```

### Evaluate CNN Model

```bash
python -m src.test_cnn
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

**Note:** The prediction page currently uses the trained MLP checkpoint. CNN evaluation is implemented separately.

## Development Milestones

| Version | Milestone |
|---|---|
| V0.1 | Initial Project Setup |
| V1.0 | Dataset Exploration and Visualization |
| V2.0 | Image Preprocessing and Data Loading |
| V3.0 | MLP Model Implementation and Training |
| V4.0 | CNN Implementation and Application |

## Future Enhancements

- Improve classification accuracy through model optimization.
- Experiment with advanced CNN architectures.
- Implement transfer learning using pretrained models.
- Integrate CNN predictions into the Streamlit application.
- Improve the user interface and prediction visualization.
- Explore deployment options for public access.

## Author

**PrasanthKumarCodes**

GitHub: https://github.com/PrasanthKumarCodes

---

If you find this project interesting, consider giving the repository a star!
