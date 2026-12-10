
from pathlib import Path
import json

import torch
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from resnet_model import MarineResNet
from data_loader import test_loader, class_names


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "resnet_model.pth"
OUTPUT_PATH = ROOT / "outputs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")
NUM_CLASSES = len(class_names)


# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ResNet checkpoint not found: {MODEL_PATH}\n"
        "Run train_resnet.py first."
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint.get("class_names") != class_names:
    raise ValueError(
        "Checkpoint class names do not match the current dataset."
    )

print("\nLoading trained ResNet18 model...")


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

model = MarineResNet(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("ResNet18 checkpoint loaded successfully.")


# --------------------------------------------------
# MODEL TESTING
# --------------------------------------------------

all_predictions = []
all_labels = []

print("\nRESNET18 TESTING STARTED")
print("-" * 45)

with torch.inference_mode():

    for batch_index, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

        if (batch_index + 1) % 20 == 0:
            print(
                f"Processed batch "
                f"{batch_index + 1}/{len(test_loader)}"
            )


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
) * 100

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nRESNET18 TEST RESULTS")
print("=" * 45)

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall: {recall:.4f}")
print(f"Weighted F1-Score: {f1:.4f}")

print(
    f"Best Validation Accuracy: "
    f"{checkpoint['best_val_accuracy']:.2f}%"
)

print(f"Best Epoch: {checkpoint['epoch']}")


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    OUTPUT_PATH / "resnet_classification_report.csv"
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(15, 12))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("ResNet18 Confusion Matrix")
plt.colorbar()

plt.xticks(
    range(NUM_CLASSES),
    class_names,
    rotation=90
)

plt.yticks(
    range(NUM_CLASSES),
    class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "resnet_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# SAVE TEST METRICS
# --------------------------------------------------

metrics = {
    "model": "ResNet18 - ImageNet Transfer Learning",
    "test_accuracy": accuracy,
    "weighted_precision": precision,
    "weighted_recall": recall,
    "weighted_f1_score": f1,
    "best_validation_accuracy": checkpoint["best_val_accuracy"],
    "best_epoch": checkpoint["epoch"],
    "image_size": checkpoint.get("image_size", 224),
    "pretrained": checkpoint.get("pretrained", True)
}

with open(
    OUTPUT_PATH / "resnet_test_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nRESNET18 EVALUATION COMPLETED")
print("-" * 45)

print("Classification report saved.")
print("Confusion matrix saved.")
print("Test metrics saved.")

print("\nOutput directory:", OUTPUT_PATH)
