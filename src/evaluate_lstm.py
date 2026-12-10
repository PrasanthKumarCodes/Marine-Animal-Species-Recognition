
import json
from pathlib import Path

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

from lstm_model import MarineLSTM
from data_loader import test_loader, class_names


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = Path("models/lstm_model.pth")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------

def main():

    print("=" * 60)
    print("MARINE ANIMAL SPECIES RECOGNITION - LSTM EVALUATION")
    print("=" * 60)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    saved_class_names = checkpoint["class_names"]

    if saved_class_names != class_names:
        raise ValueError("Class names do not match the checkpoint!")

    model = MarineLSTM(
        num_classes=checkpoint["num_classes"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        pretrained=False
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint loaded successfully!")
    print("Best validation accuracy:",
          f'{checkpoint["best_val_accuracy"]:.2f}%')
    print("Best epoch:", checkpoint["epoch"])
    print("Device:", DEVICE)


    # --------------------------------------------------
    # Generate predictions
    # --------------------------------------------------

    all_predictions = []
    all_labels = []

    print("\nEvaluating on test dataset...")

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())


    # --------------------------------------------------
    # Calculate evaluation metrics
    # --------------------------------------------------

    accuracy = accuracy_score(all_labels, all_predictions)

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

    print("\n" + "=" * 60)
    print("LSTM TEST RESULTS")
    print("=" * 60)

    print(f"Test Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1 Score:       {f1:.4f}")
    print("Test Samples:", len(all_labels))


    # --------------------------------------------------
    # Classification report
    # --------------------------------------------------

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = OUTPUT_DIR / "lstm_classification_report.csv"
    report_df.to_csv(report_path)

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )


    # --------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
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

    plt.title("CNN-LSTM Confusion Matrix")
    plt.tight_layout()

    cm_path = OUTPUT_DIR / "lstm_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()


    # --------------------------------------------------
    # Save predictions
    # --------------------------------------------------

    predictions_df = pd.DataFrame({
        "Actual": [class_names[i] for i in all_labels],
        "Predicted": [class_names[i] for i in all_predictions],
        "Correct": [
            actual == predicted
            for actual, predicted in zip(all_labels, all_predictions)
        ]
    })

    predictions_path = OUTPUT_DIR / "lstm_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)


    # --------------------------------------------------
    # Save test metrics
    # --------------------------------------------------

    metrics = {
        "model": "CNN-LSTM",
        "test_accuracy": accuracy,
        "weighted_precision": precision,
        "weighted_recall": recall,
        "weighted_f1_score": f1,
        "test_samples": len(all_labels),
        "best_validation_accuracy": checkpoint["best_val_accuracy"],
        "best_epoch": checkpoint["epoch"]
    }

    metrics_path = OUTPUT_DIR / "lstm_test_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)


    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("LSTM EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("Classification Report:", report_path)
    print("Confusion Matrix:", cm_path)
    print("Predictions:", predictions_path)
    print("Test Metrics:", metrics_path)


if __name__ == "__main__":
    main()
