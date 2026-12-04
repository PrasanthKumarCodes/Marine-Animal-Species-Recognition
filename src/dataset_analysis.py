
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("=" * 55)
print("MARINE ANIMAL SPECIES RECOGNITION")
print("DATASET EXPLORATION - V1.0")
print("=" * 55)

if not DATASET_PATH.exists():
    print("Dataset folder not found!")
    raise SystemExit

print("\nDataset location:", DATASET_PATH)

total_images = 0

for folder in sorted(DATASET_PATH.iterdir()):
    if folder.is_dir():
        images = [
            file for file in folder.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"\nFolder: {folder.name}")
        print("Images:", len(images))

        total_images += len(images)

print("\n" + "=" * 55)
print("TOTAL IMAGES:", total_images)
print("=" * 55)

print("\nDATASET FOLDER STRUCTURE:")

for path in sorted(DATASET_PATH.rglob("*")):
    relative_path = path.relative_to(DATASET_PATH)
    depth = len(relative_path.parts)

    if depth <= 3:
        prefix = "    " * (depth - 1)
        if path.is_dir():
            print(prefix + path.name + "/")
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            print(prefix + path.name)
