
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "Marine_Animal_Dataset"

IMAGE_SIZE = 128
BATCH_SIZE = 16
RANDOM_STATE = 42

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3)
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3)
])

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

assert train_dataset.class_to_idx == val_dataset.class_to_idx
assert train_dataset.class_to_idx == test_dataset.class_to_idx

train_data = Subset(train_dataset, train_indices)
val_data = Subset(val_dataset, val_indices)
test_data = Subset(test_dataset, test_indices)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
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

print("\nDATASET PREPARATION COMPLETE")
print("-" * 40)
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
