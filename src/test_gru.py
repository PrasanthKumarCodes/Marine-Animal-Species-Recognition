
import sys
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from gru_model import MarineGRU
from data_loader import test_loader, class_names


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "gru_model.pth"
OUTPUT_PATH = ROOT / "outputs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("=" * 65)
print("MARINE ANIMAL SPECIES RECOGNITION - GRU TEST EVALUATION")
print("=" * 65)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"GRU checkpoint not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

print("\nCHECKPOINT INFORMATION")
print("-" * 45)

print("Number of classes:", checkpoint["num_classes"])
print("Hidden size:", checkpoint["hidden_size"])
print("Number of layers:", checkpoint["num_layers"])
print("Best training epoch:", checkpoint["epoch"])
print(
    "Best validation accuracy:",
    f"{checkpoint['best_val_accuracy']:.2f}%"
)
print("Image size:", checkpoint["image_size"])


# ============================================================
# INITIALIZE GRU MODEL
# ============================================================

model = MarineGRU(
    num_classes=checkpoint["num_classes"],
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"],
    pretrained=checkpoint["pretrained"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("\nGRU MODEL LOADED SUCCESSFULLY")


# ============================================================
# VERIFY CLASS NAMES
# ============================================================

saved_class_names = checkpoint["class_names"]

if list(saved_class_names) != list(class_names):
    raise ValueError(
        "Class names in checkpoint and data loader do not match!"
    )

print("Class names verified:", len(class_names))


# ============================================================
# TEST EVALUATION
# ============================================================

criterion = nn.CrossEntropyLoss()

all_predictions = []
all_labels = []

total_loss = 0.0
total_samples = 0

print("\nSTARTING TEST EVALUATION...")
print("-" * 45)

with torch.inference_mode():

    for batch_index, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        predictions = torch.argmax(outputs, dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        print(
            f"Processed batch: {batch_index + 1}/{len(test_loader)}"
        )


# ============================================================
# CALCULATE METRICS
# ============================================================

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
) * 100

average_test_loss = total_loss / total_samples

print("\n" + "=" * 65)
print("GRU TEST RESULTS")
print("=" * 65)

print("Total test images:", total_samples)

print(f"Test Accuracy: {test_accuracy:.2f}%")

print(f"Test Loss: {average_test_loss:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")
print("-" * 65)

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "Marine Animal Recognition - GRU Confusion Matrix",
    fontsize=16
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

confusion_path = OUTPUT_PATH / "gru_confusion_matrix.png"

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SAVE EVALUATION RESULTS
# ============================================================

results_path = OUTPUT_PATH / "gru_test_results.txt"

with open(results_path, "w", encoding="utf-8") as file:

    file.write("MARINE ANIMAL SPECIES RECOGNITION - GRU TEST RESULTS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Test Images: {total_samples}\n")
    file.write(f"Test Accuracy: {test_accuracy:.2f}%\n")
    file.write(f"Test Loss: {average_test_loss:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write("-" * 60 + "\n")
    file.write(report)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("GRU TEST EVALUATION COMPLETED")
print("=" * 65)

print(f"Test Accuracy: {test_accuracy:.2f}%")
print(f"Test Loss: {average_test_loss:.4f}")

print("\nSaved Files:")
print("1.", results_path)
print("2.", confusion_path)

print("\nProcess completed successfully.")
