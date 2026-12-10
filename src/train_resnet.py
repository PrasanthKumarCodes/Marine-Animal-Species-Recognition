
from pathlib import Path
import time
import json

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from resnet_model import MarineResNet
from data_loader import train_loader, val_loader, test_loader, class_names


# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models"
OUTPUT_PATH = ROOT / "outputs"

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

# Configuration
torch.set_num_threads(4)

DEVICE = torch.device("cpu")
EPOCHS = 5
LEARNING_RATE = 0.0001
NUM_CLASSES = len(class_names)

# Model
model = MarineResNet(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0
best_epoch = 0

training_start = time.time()

print("\nRESNET TRAINING STARTED")
print("-" * 45)

for epoch in range(EPOCHS):

    epoch_start = time.time()

    # Training
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)}"
            )

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= val_total
    val_accuracy = 100 * val_correct / val_total

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    elapsed = time.time() - epoch_start

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print(f"Time: {elapsed / 60:.2f} minutes")

    # Save best checkpoint
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": NUM_CLASSES,
                "epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy
            },
            MODEL_PATH / "resnet_model.pth"
        )

        print("Best ResNet model saved!")

print("\nRESNET TRAINING COMPLETED")
print("Best Epoch:", best_epoch)
print("Best Validation Accuracy:", round(best_val_accuracy, 2), "%")

total_time = time.time() - training_start

print("Total Training Time:", round(total_time / 60, 2), "minutes")

# Save training history
history = {
    "train_losses": train_losses,
    "val_losses": val_losses,
    "train_accuracies": train_accuracies,
    "val_accuracies": val_accuracies,
    "best_epoch": best_epoch,
    "best_val_accuracy": best_val_accuracy,
    "training_time_minutes": total_time / 60
}

with open(OUTPUT_PATH / "resnet_training_history.json", "w") as file:
    json.dump(history, file, indent=4)

# Loss graph
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "resnet_loss.png")
plt.close()

# Accuracy graph
plt.figure(figsize=(10, 5))
plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("ResNet Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "resnet_accuracy.png")
plt.close()

print("\nResNet training files saved!")
print("Best model:", MODEL_PATH / "resnet_model.pth")
print("Training history:", OUTPUT_PATH / "resnet_training_history.json")
