
import torch
from cnn_model import MarineAnimalCNN

model = MarineAnimalCNN(num_classes=23)

sample_input = torch.randn(16, 3, 128, 128)

output = model(sample_input)

print("CNN MODEL VERIFICATION")
print("-" * 35)
print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", sum(p.numel() for p in model.parameters()))

print("\nCNN model created successfully!")
