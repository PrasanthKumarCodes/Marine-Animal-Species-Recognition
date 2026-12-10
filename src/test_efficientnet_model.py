
import torch

from efficientnet_model import MarineEfficientNet


# Configuration
NUM_CLASSES = 23
IMAGE_SIZE = 224
BATCH_SIZE = 16

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# Initialize model
model = MarineEfficientNet(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

# Dummy input
dummy_input = torch.randn(
    BATCH_SIZE,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE
).to(DEVICE)

model.eval()

with torch.inference_mode():
    output = model(dummy_input)


# Count parameters
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)


# Display results
print("\nEFFICIENTNET-B0 MODEL VERIFICATION")
print("=" * 45)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)

print("Total parameters:", f"{total_parameters:,}")
print("Trainable parameters:", f"{trainable_parameters:,}")

print("Number of classes:", NUM_CLASSES)
print("Image size:", IMAGE_SIZE)
print("Device:", DEVICE)

assert output.shape == (BATCH_SIZE, NUM_CLASSES)

print("\nModel verification successful!")
