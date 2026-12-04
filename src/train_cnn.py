
from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from cnn_model import MarineAnimalCNN
from data_loader import train_loader, val_loader, test_loader, class_names

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models"
OUTPUT_PATH = PROJECT_ROOT / "outputs"

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

torch.set_num_threads(4)

DEVICE = torch.device("cpu")
EPOCHS = 5
LEARNING_RATE = 0.001

model = MarineAnimalCNN(num_classes=len(class_names)).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0

print("\nCNN TRAINING STARTED")
print("-" * 40)

for epoch in range(EPOCHS):

    start_time = time.time()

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

    elapsed = time.time() - start_time

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print(f"Time: {elapsed / 60:.2f} minutes")

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "val_accuracy": best_val_accuracy
        }, MODEL_PATH / "cnn_model.pth")

print("\nCNN TRAINING COMPLETED")
print("Best Validation Accuracy:", round(best_val_accuracy, 2), "%")

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "cnn_loss.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "cnn_accuracy.png")
plt.show()

checkpoint = torch.load(
    MODEL_PATH / "cnn_model.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:

        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.tolist())

from sklearn.metrics import classification_report, confusion_matrix

test_accuracy = 100 * sum(
    p == t for p, t in zip(all_predictions, all_labels)
) / len(all_labels)

print("\nCNN TEST RESULTS")
print("-" * 40)
print("Test Accuracy:", round(test_accuracy, 2), "%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(14, 12))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("CNN Confusion Matrix")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "cnn_confusion_matrix.png")
plt.show()

print("\nCNN MODEL AND RESULTS SAVED!")
