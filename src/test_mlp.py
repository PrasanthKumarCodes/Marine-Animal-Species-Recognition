
import torch
from mlp_model import MarineAnimalMLP

model = MarineAnimalMLP(num_classes=23)

sample_input = torch.randn(16, 3, 128, 128)

output = model(sample_input)

print("MLP MODEL VERIFICATION")
print("-" * 35)
print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", sum(p.numel() for p in model.parameters()))

print("\nMLP model created successfully!")
