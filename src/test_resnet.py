
from pathlib import Path
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd

from resnet_model import MarineResNet
from data_loader import test_loader, class_names

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "resnet_model.pth"
OUTPUT_PATH = ROOT / "outputs"

DEVICE = torch.device("cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = MarineResNet(
    num_classes=len(class_names),
    pretrained=False
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_predictions = []
all_labels = []

print("\nRESNET TESTING STARTED")

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

accuracy = accuracy_score(all_labels, all_predictions) * 100

print("\nRESNET TEST RESULTS")
print("-" * 40)
print(f"Test Accuracy: {accuracy:.2f}%")

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    OUTPUT_PATH / "resnet_classification_report.csv"
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(14, 12))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("ResNet Confusion Matrix")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(OUTPUT_PATH / "resnet_confusion_matrix.png")
plt.close()

import json

metrics = {
    "model": "ResNet18",
    "test_accuracy": accuracy,
    "best_validation_accuracy": checkpoint["best_val_accuracy"],
    "best_epoch": checkpoint["epoch"]
}

with open(OUTPUT_PATH / "resnet_test_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nResNet evaluation completed!")
print("Results saved in outputs/")
