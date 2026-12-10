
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

from resnet_model import MarineResNet
from data_loader import (
    train_loader,
    val_loader,
    class_names
)


# --------------------------------------------------
# PROJECT PATHS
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

# Maximum epochs for each stage
STAGE_EPOCHS = [2, 3, 5]

# Learning rates for each stage
CLASSIFIER_LR = 0.001
LAYER4_LR = 0.0001
FULL_MODEL_LR = 0.00002

WEIGHT_DECAY = 0.0001

PATIENCE = 3
MIN_DELTA = 0.001

CHECKPOINT_PATH = MODEL_PATH / "resnet_model.pth"


# --------------------------------------------------
# MODEL
# --------------------------------------------------

print("\nLoading ImageNet-pretrained ResNet18...")

model = MarineResNet(
    num_classes=NUM_CLASSES,
    pretrained=True
).to(DEVICE)

print("Pretrained ResNet18 loaded successfully.")


# --------------------------------------------------
# LOSS FUNCTION
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.05
)


# --------------------------------------------------
# TRAINING HISTORY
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
epochs_without_improvement = 0

best_model_state = None

training_start = time.time()


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(model, optimizer):

    model.train()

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

        # Helps prevent unusually large gradients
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

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate(model):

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

    val_loss = running_loss / total
    val_accuracy = 100.0 * correct / total

    return val_loss, val_accuracy


# --------------------------------------------------
# STAGED FINE-TUNING
# --------------------------------------------------

stages = [
    {
        "name": "Stage 1 - Classifier Training",
        "epochs": STAGE_EPOCHS[0],
        "learning_rate": CLASSIFIER_LR,
        "unfreeze": "classifier"
    },
    {
        "name": "Stage 2 - Layer4 Fine-Tuning",
        "epochs": STAGE_EPOCHS[1],
        "learning_rate": LAYER4_LR,
        "unfreeze": "layer4"
    },
    {
        "name": "Stage 3 - Full Model Fine-Tuning",
        "epochs": STAGE_EPOCHS[2],
        "learning_rate": FULL_MODEL_LR,
        "unfreeze": "all"
    }
]


print("\nRESNET18 TRANSFER LEARNING STARTED")
print("=" * 55)

stop_training = False

for stage in stages:

    print("\n" + "=" * 55)
    print(stage["name"])
    print("=" * 55)

    # Configure trainable layers
    if stage["unfreeze"] == "classifier":

        model.freeze_backbone()

        trainable_parameters = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        optimizer = optim.AdamW(
            trainable_parameters,
            lr=stage["learning_rate"],
            weight_decay=WEIGHT_DECAY
        )

    elif stage["unfreeze"] == "layer4":

        model.unfreeze_layer4()

        optimizer = optim.AdamW(
            [
                {
                    "params": model.resnet.layer4.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.fc.parameters(),
                    "lr": stage["learning_rate"] * 10
                }
            ],
            weight_decay=WEIGHT_DECAY
        )

    else:

        model.unfreeze_all()

        optimizer = optim.AdamW(
            [
                {
                    "params": model.resnet.conv1.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.bn1.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.layer1.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.layer2.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.layer3.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.layer4.parameters(),
                    "lr": stage["learning_rate"]
                },
                {
                    "params": model.resnet.fc.parameters(),
                    "lr": stage["learning_rate"] * 10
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

    for stage_epoch in range(stage["epochs"]):

        global_epoch += 1

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model,
            optimizer
        )

        val_loss, val_accuracy = validate(model)

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[-1]["lr"]

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)

        history["train_accuracies"].append(train_accuracy)
        history["val_accuracies"].append(val_accuracy)

        history["learning_rates"].append(current_lr)
        history["stage_names"].append(stage["name"])

        elapsed = time.time() - epoch_start

        print(f"\nEpoch [{global_epoch}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Time: {elapsed / 60:.2f} minutes")

        # Save best model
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

            print("\nBest ResNet checkpoint saved!")

        else:

            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            stop_training = True
            break

    if stop_training:
        break


# --------------------------------------------------
# RESTORE BEST MODEL
# --------------------------------------------------

if best_model_state is not None:

    model.load_state_dict(best_model_state)


# --------------------------------------------------
# TRAINING SUMMARY
# --------------------------------------------------

total_time = time.time() - training_start

print("\nRESNET TRAINING COMPLETED")
print("=" * 55)

print("Best Epoch:", best_epoch)
print("Best Validation Accuracy:", round(best_val_accuracy, 2), "%")
print("Total Training Time:", round(total_time / 60, 2), "minutes")


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

history["best_epoch"] = best_epoch
history["best_val_accuracy"] = best_val_accuracy
history["training_time_minutes"] = total_time / 60

with open(
    OUTPUT_PATH / "resnet_training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# --------------------------------------------------
# LOSS GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    history["train_losses"],
    label="Training Loss"
)

plt.plot(
    history["val_losses"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "resnet_loss.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# ACCURACY GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    history["train_accuracies"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracies"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("ResNet18 Training and Validation Accuracy")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "resnet_accuracy.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# LEARNING RATE GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    history["learning_rates"],
    label="Learning Rate"
)

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("ResNet18 Learning Rate Schedule")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "resnet_learning_rate.png",
    dpi=300
)

plt.close()


print("\nTraining files saved successfully!")
print("Best model:", CHECKPOINT_PATH)
print("Training history:", OUTPUT_PATH / "resnet_training_history.json")
