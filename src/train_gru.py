
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from gru_model import MarineGRU
from data_loader import train_loader, val_loader, class_names


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")

NUM_CLASSES = len(class_names)
HIDDEN_SIZE = 256
NUM_LAYERS = 2

STAGE1_EPOCHS = 2
STAGE2_EPOCHS = 3
TOTAL_EPOCHS = STAGE1_EPOCHS + STAGE2_EPOCHS

CHECKPOINT_PATH = Path("models/gru_model.pth")
OUTPUT_PATH = Path("outputs/gru_training_history.json")

CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Training function
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# Validation function
# --------------------------------------------------

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# Main training
# --------------------------------------------------

def main():

    print("=" * 55)
    print("MARINE ANIMAL SPECIES RECOGNITION - GRU TRAINING")
    print("=" * 55)

    print("Device:", DEVICE)
    print("Number of classes:", NUM_CLASSES)
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    model = MarineGRU(
        num_classes=NUM_CLASSES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": []
    }

    best_val_accuracy = 0.0
    best_epoch = 0

    patience = 2
    epochs_without_improvement = 0

    start_time = time.time()

    # ==============================================
    # STAGE 1: Train GRU and classifier
    # ==============================================

    print("\nSTAGE 1: Training GRU and classifier")
    print("CNN backbone is frozen.")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001,
        weight_decay=0.01
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    for epoch in range(STAGE1_EPOCHS):

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(current_lr)

        print(f"\nEpoch [{epoch + 1}/{TOTAL_EPOCHS}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Learning Rate: {current_lr:.6f}")
        print(f"Time: {(time.time() - epoch_start) / 60:.2f} minutes")

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": NUM_CLASSES,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy,
                "image_size": 224,
                "pretrained": True
            }, CHECKPOINT_PATH)

            print("Best GRU checkpoint saved!")

        else:
            epochs_without_improvement += 1

    # ==============================================
    # STAGE 2: Fine-tune ResNet18 layer4
    # ==============================================

    print("\nSTAGE 2: Fine-tuning ResNet18 layer4")

    model.unfreeze_cnn()

    optimizer = AdamW([
        {
            "params": model.feature_extractor[7].parameters(),
            "lr": 0.00001
        },
        {
            "params": model.gru.parameters(),
            "lr": 0.0001
        },
        {
            "params": model.classifier.parameters(),
            "lr": 0.0001
        }
    ], weight_decay=0.01)

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    for epoch in range(STAGE2_EPOCHS):

        if epochs_without_improvement >= patience:

            print("\nEarly stopping: No validation improvement.")
            break

        epoch_start = time.time()

        overall_epoch = STAGE1_EPOCHS + epoch + 1

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(current_lr)

        print(f"\nEpoch [{overall_epoch}/{TOTAL_EPOCHS}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Learning Rate: {current_lr:.6f}")
        print(f"Time: {(time.time() - epoch_start) / 60:.2f} minutes")

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = overall_epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": NUM_CLASSES,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy,
                "image_size": 224,
                "pretrained": True
            }, CHECKPOINT_PATH)

            print("Best GRU checkpoint saved!")

        else:
            epochs_without_improvement += 1

    # ==============================================
    # Save training history
    # ==============================================

    total_time = (time.time() - start_time) / 60

    with open(OUTPUT_PATH, "w") as file:
        json.dump(history, file, indent=4)

    print("\n" + "=" * 55)
    print("GRU TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
    print(f"Total Training Time: {total_time:.2f} minutes")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training History:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
