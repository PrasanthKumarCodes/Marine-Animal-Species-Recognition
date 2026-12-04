
from pathlib import Path
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs"

IMAGE_SIZE = 128

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_path = next(
    (p for p in DATASET_PATH.rglob("*")
     if p.is_file() and p.suffix.lower() in image_extensions),
    None
)

if image_path is None:
    raise FileNotFoundError("No images found in dataset!")

image = Image.open(image_path).convert("RGB")

processed_image = transform(image)

print("Original image size:", image.size)
print("Processed tensor shape:", processed_image.shape)
print("Tensor minimum:", processed_image.min().item())
print("Tensor maximum:", processed_image.max().item())

display_image = processed_image.permute(1, 2, 0)
display_image = (display_image * 0.5) + 0.5
display_image = display_image.clamp(0, 1)

plt.figure(figsize=(5, 5))
plt.imshow(display_image.numpy())
plt.title("Preprocessed Marine Animal Image")
plt.axis("off")
plt.tight_layout()

OUTPUT_PATH.mkdir(exist_ok=True)
plt.savefig(OUTPUT_PATH / "preprocessed_image.png")
plt.show()
