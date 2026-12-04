import torch
import torchvision
import numpy as np

print("Marine Animal Species Recognition")
print("----------------------------------")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)

print("CUDA Available:", torch.cuda.is_available())
print("Device: CPU")

print("\nProject environment is ready!")