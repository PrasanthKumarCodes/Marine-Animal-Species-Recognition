
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset"

print("\nDATASET FOLDER STRUCTURE")
print("-" * 45)

def inspect_folder(path, level=0, max_depth=4):
    if level > max_depth:
        return

    folders = sorted(
        p for p in path.iterdir() if p.is_dir()
    )

    for folder in folders:
        image_count = sum(
            1 for f in folder.iterdir()
            if f.is_file() and f.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )

        print(
            "    " * level
            + f"{folder.name}/ ({image_count} direct images)"
        )

        inspect_folder(folder, level + 1, max_depth)

inspect_folder(DATASET_PATH)
