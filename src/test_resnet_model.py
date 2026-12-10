
import torch
from resnet_model import MarineResNet

model = MarineResNet(num_classes=23, pretrained=False)

dummy_input = torch.randn(16, 3, 128, 128)

model.eval()

with torch.no_grad():
    output = model(dummy_input)

print("RESNET MODEL VERIFICATION")
print("-" * 40)
print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", parameters)
print("Model verification successful!")
