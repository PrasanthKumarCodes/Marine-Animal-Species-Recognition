
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "outputs"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train", "training", "test", "testing", "val", "valid", "validation"}

OUTPUT_PATH.mkdir(exist_ok=True)

folders = [p for p in DATASET_PATH.iterdir() if p.is_dir()]
is_split = any(p.name.lower() in SPLITS for p in folders)

categories = []

if is_split:
    for split in folders:
        if split.name.lower() in SPLITS:
            categories.extend(
                p for p in split.iterdir() if p.is_dir()
            )
else:
    categories = folders

samples = []

for category in categories:
    images = [
        f for f in category.rglob("*")
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    ]

    if images:
        samples.append((category.name, random.choice(images)))

samples = samples[:8]

if not samples:
    raise ValueError("No images found. Check the dataset folder.")

plt.figure(figsize=(12, 8))

for i, (name, path) in enumerate(samples):
    image = Image.open(path).convert("RGB")

    plt.subplot(2, 4, i + 1)
    plt.imshow(image)
    plt.title(name)
    plt.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_PATH / "sample_images.png")
plt.show()
