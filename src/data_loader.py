
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "Marine_Animal_Dataset"

IMAGE_SIZE = 224
BATCH_SIZE = 16
RANDOM_STATE = 42

# ImageNet normalization for pretrained ResNet18
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Reproducibility
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# --------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


# --------------------------------------------------
# DATASET AND STRATIFIED SPLIT
# --------------------------------------------------

base_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH)
)

targets = base_dataset.targets
indices = list(range(len(base_dataset)))

train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=targets
)

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=[targets[i] for i in temp_indices]
)


# Separate dataset instances allow different transforms
train_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=test_transform
)

test_dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=test_transform
)


# Verify identical class ordering
assert train_dataset.class_to_idx == val_dataset.class_to_idx
assert train_dataset.class_to_idx == test_dataset.class_to_idx


# Create subsets
train_data = Subset(train_dataset, train_indices)
val_data = Subset(val_dataset, val_indices)
test_data = Subset(test_dataset, test_indices)


# Reproducible shuffle
generator = torch.Generator()
generator.manual_seed(RANDOM_STATE)


# --------------------------------------------------
# DATA LOADERS
# --------------------------------------------------

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


class_names = train_dataset.classes


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

print("\nDATASET PREPARATION COMPLETE")
print("-" * 45)

print("Number of classes:", len(class_names))
print("Class names:", class_names)
print("Total images:", len(base_dataset))
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Testing images:", len(test_data))

images, labels = next(iter(train_loader))

print("\nBATCH VERIFICATION")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image data type:", images.dtype)
print("Label data type:", labels.dtype)

print("\nDataLoaders created successfully!")
