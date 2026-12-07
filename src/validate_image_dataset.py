
import os
import hashlib
from pathlib import Path
from collections import Counter

from PIL import Image
import pandas as pd

# Dataset paths
BASE_DIR = Path("data/image_validation")

CLASSES = ["blood_cell", "not_blood_cell"]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MIN_SIZE = 64

results = []
corrupted = []
duplicates = []

seen_hashes = {}

print("=" * 55)
print("IMAGE VALIDATION DATASET CHECK")
print("=" * 55)

for class_name in CLASSES:

    folder = BASE_DIR / class_name

    print(f"\nChecking: {class_name}")

    image_files = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    ]

    valid_count = 0

    for image_path in image_files:

        try:
            with Image.open(image_path) as img:

                img.verify()

            with Image.open(image_path) as img:

                width, height = img.size
                image_format = img.format

                if width < MIN_SIZE or height < MIN_SIZE:
                    corrupted.append(str(image_path))
                    continue

                img = img.convert("RGB")

                image_hash = hashlib.md5(
                    img.tobytes()
                ).hexdigest()

                if image_hash in seen_hashes:

                    duplicates.append({
                        "duplicate": str(image_path),
                        "original": seen_hashes[image_hash]
                    })

                    continue

                seen_hashes[image_hash] = str(image_path)

                results.append({
                    "image_path": str(image_path),
                    "class_name": class_name,
                    "width": width,
                    "height": height,
                    "format": image_format
                })

                valid_count += 1

        except Exception:
            corrupted.append(str(image_path))

    print("Total images:", len(image_files))
    print("Valid images:", valid_count)

# Create report
df = pd.DataFrame(results)

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

df.to_csv(
    output_dir / "image_validation_report.csv",
    index=False
)

print("\n" + "=" * 55)
print("FINAL VALIDATION SUMMARY")
print("=" * 55)

print("\nValid image distribution:")

if not df.empty:
    print(df["class_name"].value_counts())

print("\nTotal valid images:", len(df))
print("Corrupted / undersized images:", len(corrupted))
print("Duplicate images:", len(duplicates))

print("\nImage dimensions:")
if not df.empty:
    print(df.groupby("class_name")[["width", "height"]].describe())

# Save issue reports
pd.DataFrame(
    {"image_path": corrupted}
).to_csv(
    output_dir / "corrupted_images.csv",
    index=False
)

pd.DataFrame(duplicates).to_csv(
    output_dir / "duplicate_images.csv",
    index=False
)

print("\nReports saved inside results/")

print("=" * 55)
print("DATASET VALIDATION COMPLETED")
print("=" * 55)
