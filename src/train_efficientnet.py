
from pathlib import Path
import time
import json
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from efficientnet_model import MarineEfficientNet
from data_loader import train_loader, val_loader, class_names


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models"
OUTPUT_PATH = ROOT / "outputs"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

NUM_CLASSES = len(class_names)

STAGE_1_EPOCHS = 2
STAGE_2_EPOCHS = 4

CLASSIFIER_LR = 0.001
FINE_TUNE_LR = 0.00005

WEIGHT_DECAY = 0.0001

PATIENCE = 2
MIN_DELTA = 0.001

CHECKPOINT_PATH = MODEL_PATH / "efficientnet_model.pth"


# --------------------------------------------------
# MODEL
# --------------------------------------------------

print("\nLoading ImageNet-pretrained EfficientNet-B0...")

model = MarineEfficientNet(
    num_classes=NUM_CLASSES,
    pretrained=True
).to(DEVICE)

print("EfficientNet-B0 loaded successfully.")


# --------------------------------------------------
# LOSS
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.05
)


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

history = {
    "train_losses": [],
    "val_losses": [],
    "train_accuracies": [],
    "val_accuracies": [],
    "learning_rates": [],
    "stage_names": []
}

best_val_accuracy = 0.0
best_epoch = 0
global_epoch = 0
best_model_state = None

training_start = time.time()


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch():

    model.train()

    # Keep frozen BatchNorm layers in evaluation mode
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)}"
            )

    return running_loss / total, 100.0 * correct / total


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


# --------------------------------------------------
# FINE-TUNING STAGES
# --------------------------------------------------

stages = [
    {
        "name": "Stage 1 - Classifier Training",
        "epochs": STAGE_1_EPOCHS,
        "lr": CLASSIFIER_LR,
        "mode": "classifier"
    },
    {
        "name": "Stage 2 - Final Feature Fine-Tuning",
        "epochs": STAGE_2_EPOCHS,
        "lr": FINE_TUNE_LR,
        "mode": "features"
    }
]


print("\nEFFICIENTNET-B0 TRANSFER LEARNING STARTED")
print("=" * 55)

stop_training = False

for stage in stages:

    print("\n" + "=" * 55)
    print(stage["name"])
    print("=" * 55)

    if stage["mode"] == "classifier":

        model.freeze_backbone()

        trainable = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        optimizer = optim.AdamW(
            trainable,
            lr=stage["lr"],
            weight_decay=WEIGHT_DECAY
        )

    else:

        model.unfreeze_features()

        optimizer = optim.AdamW(
            [
                {
                    "params": model.efficientnet.features.parameters(),
                    "lr": stage["lr"]
                },
                {
                    "params": model.efficientnet.classifier.parameters(),
                    "lr": stage["lr"] * 10
                }
            ],
            weight_decay=WEIGHT_DECAY
        )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
        min_lr=1e-7
    )

    epochs_without_improvement = 0

    for stage_epoch in range(stage["epochs"]):

        global_epoch += 1

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch()

        val_loss, val_accuracy = validate()

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[-1]["lr"]

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)

        history["train_accuracies"].append(train_accuracy)
        history["val_accuracies"].append(val_accuracy)

        history["learning_rates"].append(current_lr)
        history["stage_names"].append(stage["name"])

        print(f"\nEpoch [{global_epoch}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Learning Rate: {current_lr:.7f}")
        print(
            f"Time: {(time.time() - epoch_start) / 60:.2f} minutes"
        )

        if val_accuracy > best_val_accuracy + MIN_DELTA:

            best_val_accuracy = val_accuracy
            best_epoch = global_epoch
            epochs_without_improvement = 0

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "model_state_dict": best_model_state,
                    "class_names": class_names,
                    "num_classes": NUM_CLASSES,
                    "epoch": best_epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "image_size": 224,
                    "pretrained": True
                },
                CHECKPOINT_PATH
            )

            print("\nBest EfficientNet checkpoint saved!")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping this stage.")
            break


# --------------------------------------------------
# RESTORE BEST MODEL
# --------------------------------------------------

if best_model_state is not None:
    model.load_state_dict(best_model_state)


# --------------------------------------------------
# SAVE HISTORY
# --------------------------------------------------

total_time = time.time() - training_start

history["best_epoch"] = best_epoch
history["best_val_accuracy"] = best_val_accuracy
history["training_time_minutes"] = total_time / 60

with open(
    OUTPUT_PATH / "efficientnet_training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# --------------------------------------------------
# GRAPHS
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(history["train_losses"], label="Training Loss")
plt.plot(history["val_losses"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("EfficientNet-B0 Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "efficientnet_loss.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(history["train_accuracies"], label="Training Accuracy")
plt.plot(history["val_accuracies"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("EfficientNet-B0 Training and Validation Accuracy")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "efficientnet_accuracy.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(history["learning_rates"], label="Learning Rate")

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("EfficientNet-B0 Learning Rate")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "efficientnet_learning_rate.png",
    dpi=300
)

plt.close()


print("\nEFFICIENTNET-B0 TRAINING COMPLETED")
print("=" * 55)

print("Best Epoch:", best_epoch)
print("Best Validation Accuracy:", round(best_val_accuracy, 2), "%")
print("Training Time:", round(total_time / 60, 2), "minutes")

print("\nModel saved:", CHECKPOINT_PATH)
print("History saved:", OUTPUT_PATH / "efficientnet_training_history.json")
