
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

from src.cnn_model import MarineAnimalCNN
from src.data_loader import test_loader, class_names


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "cnn_model.pth"
OUTPUT_PATH = PROJECT_ROOT / "outputs"

DEVICE = torch.device("cpu")


def evaluate_model():

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CNN checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

        saved_classes = checkpoint.get("class_names")

        if saved_classes is not None and list(saved_classes) != list(class_names):
            raise ValueError(
                "Checkpoint class names do not match the test dataset."
            )
    else:
        state_dict = checkpoint

    model = MarineAnimalCNN(
        num_classes=len(class_names)
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    total_images = 0

    criterion = torch.nn.CrossEntropyLoss()

    print("\nCNN TEST EVALUATION")
    print("=" * 50)

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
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

    average_loss = total_loss / total_images

    print("\nOVERALL TEST RESULTS")
    print("-" * 50)
    print(f"Test Images       : {total_images}")
    print(f"Test Accuracy     : {accuracy * 100:.2f}%")
    print(f"Test Loss         : {average_loss:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall   : {recall:.4f}")
    print(f"Weighted F1 Score : {f1:.4f}")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = OUTPUT_PATH / "cnn_classification_report.csv"
    report_df.to_csv(report_path)

    print("\nCLASSIFICATION REPORT")
    print("-" * 50)

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(19, 16))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=True,
        values_format="d"
    )

    plt.title(
        "CNN Test Confusion Matrix",
        fontsize=18,
        pad=20
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    matrix_path = OUTPUT_PATH / "cnn_confusion_matrix.png"

    plt.savefig(
        matrix_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    predictions_df = pd.DataFrame({
        "Actual Species": [
            class_names[i] for i in all_labels
        ],
        "Predicted Species": [
            class_names[i] for i in all_predictions
        ],
        "Correct": [
            actual == predicted
            for actual, predicted in zip(
                all_labels,
                all_predictions
            )
        ]
    })

    predictions_path = OUTPUT_PATH / "cnn_test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    results = {
        "test_images": total_images,
        "test_accuracy": round(accuracy * 100, 2),
        "test_loss": round(average_loss, 4),
        "weighted_precision": round(precision, 4),
        "weighted_recall": round(recall, 4),
        "weighted_f1_score": round(f1, 4)
    }

    results_path = OUTPUT_PATH / "cnn_test_metrics.json"

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nFILES GENERATED")
    print("-" * 50)
    print("Classification Report :", report_path)
    print("Confusion Matrix       :", matrix_path)
    print("Test Predictions       :", predictions_path)
    print("Test Metrics           :", results_path)

    print("\nCNN TEST EVALUATION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    evaluate_model()
