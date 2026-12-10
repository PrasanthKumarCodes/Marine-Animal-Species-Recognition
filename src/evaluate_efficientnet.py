
from pathlib import Path
import json

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from efficientnet_model import MarineEfficientNet
from data_loader import test_loader, class_names


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "efficientnet_model.pth"
OUTPUT_PATH = ROOT / "outputs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
NUM_CLASSES = len(class_names)

torch.set_num_threads(4)


# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------

print("\nEFFICIENTNET-B0 TEST EVALUATION")
print("=" * 55)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

saved_classes = checkpoint["class_names"]

if saved_classes != class_names:
    raise ValueError(
        "Class names in checkpoint do not match the dataset!"
    )

print("Checkpoint loaded successfully.")
print("Best training epoch:", checkpoint["epoch"])
print(
    "Best validation accuracy:",
    f'{checkpoint["best_val_accuracy"]:.2f}%'
)


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

model = MarineEfficientNet(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("EfficientNet-B0 model loaded successfully.")
print("Device:", DEVICE)


# --------------------------------------------------
# TEST EVALUATION
# --------------------------------------------------

all_predictions = []
all_labels = []

print("\nEvaluating test dataset...")

with torch.inference_mode():

    for batch_index, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        if (batch_index + 1) % 20 == 0:
            print(
                f"Processed {batch_index + 1}/"
                f"{len(test_loader)} batches"
            )


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

accuracy = accuracy_score(
    all_labels, all_predictions
)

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

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_text = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\nEFFICIENTNET-B0 TEST RESULTS")
print("=" * 55)

print(f"Test Samples: {len(all_labels)}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall: {recall:.4f}")
print(f"Weighted F1-Score: {f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("=" * 55)

print(report_text)


# --------------------------------------------------
# SAVE CLASSIFICATION REPORT
# --------------------------------------------------

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_PATH / "efficientnet_classification_report.csv"
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

fig, ax = plt.subplots(figsize=(18, 16))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=True,
    values_format="d"
)

plt.title("EfficientNet-B0 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "efficientnet_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "Actual": [
        class_names[i] for i in all_labels
    ],
    "Predicted": [
        class_names[i] for i in all_predictions
    ]
})

predictions_df.to_csv(
    OUTPUT_PATH / "efficientnet_predictions.csv",
    index=False
)


# --------------------------------------------------
# SAVE TEST METRICS
# --------------------------------------------------

metrics = {
    "model": "EfficientNet-B0",
    "test_samples": len(all_labels),
    "test_accuracy": accuracy * 100,
    "weighted_precision": precision,
    "weighted_recall": recall,
    "weighted_f1_score": f1,
    "best_epoch": checkpoint["epoch"],
    "best_validation_accuracy": checkpoint[
        "best_val_accuracy"
    ]
}

with open(
    OUTPUT_PATH / "efficientnet_test_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nEVALUATION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("Classification report saved.")
print("Confusion matrix saved.")
print("Predictions saved.")
print("Test metrics saved.")

print("\nOutput directory:", OUTPUT_PATH)
