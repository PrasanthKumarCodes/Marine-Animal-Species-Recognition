
# Marine Animal Species Recognition

A Deep Learning based image classification project that recognizes marine animal species across 23 categories using PyTorch.

## Project Overview

This project explores marine animal image classification using neural network architectures. It includes dataset exploration, image preprocessing, MLP implementation, CNN implementation and an interactive Streamlit frontend.

## Project Objectives

- Classify marine animal images into 23 categories.
- Explore and preprocess an image dataset.
- Implement and train MLP and CNN architectures.
- Evaluate model performance.
- Build an interactive image recognition interface.

## Dataset

- Total images: 13,711
- Number of classes: 23
- Training images: 9,597
- Validation images: 2,057
- Testing images: 2,057
- Image dimensions: 128 × 128

### Classes

Clams, Corals, Crabs, Dolphin, Eel, Fish, Jelly Fish, Lobster, Nudibranchs, Octopus, Otter, Penguin, Puffers, Sea Rays, Sea Urchins, Seahorse, Seal, Sharks, Shrimp, Squid, Starfish, Turtle_Tortoise and Whale.

## Implemented Models

### 1. Multi-Layer Perceptron (MLP)

- Implemented using PyTorch.
- Trained for 5 epochs.
- Test accuracy: 22.41%.
- Best validation accuracy: 22.85%.

### 2. Custom Convolutional Neural Network (CNN)

- Implemented using convolutional and pooling layers.
- Trained for 5 epochs.
- Training accuracy: 38.53%.
- Best validation accuracy: 39.96%.
- Test-set evaluation is pending.

## Project Structure

```text
Marine_Animal_Recognition/
├── models/
├── outputs/
├── src/
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Streamlit

## Installation

Clone the repository:

```bash
git clone https://github.com/PrasanthKumarCodes/Marine-Animal-Species-Recognition.git
```

Navigate to the project:

```bash
cd Marine_Animal_Recognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Download the Sea Animals dataset from Kaggle and extract it into:

```text
dataset/Marine_Animal_Dataset/
```

Each animal category should have its own folder.

## Run the Application

From the project root:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Current Project Status

- Initial environment setup: Completed
- Dataset exploration: Completed
- Data preprocessing: Completed
- MLP implementation and training: Completed
- Custom CNN implementation and training: Completed
- CNN test evaluation: Pending
- Additional architectures: Planned

## Future Enhancements

- CNN test-set evaluation
- ResNet transfer learning
- Vision Transformer exploration
- Further improvements to recognition performance

## SDG Alignment

**SDG 14 – Life Below Water**

The project supports awareness and understanding of marine biodiversity through image classification.

## Author

Marine Animal Species Recognition Project
