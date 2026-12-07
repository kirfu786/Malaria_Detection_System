from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project directories
BASE_DIR = Path("data/image_validation")
OUTPUT_DIR = Path("data/splits")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "blood_cell": 1,
    "not_blood_cell": 0
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Collect valid image paths
records = []

for class_name, label in CLASSES.items():

    folder = BASE_DIR / class_name

    image_files = [
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    ]

    for image_path in image_files:

        records.append({
            "image_path": image_path.as_posix(),
            "class_name": class_name,
            "label": label
        })

df = pd.DataFrame(records)

print("=" * 55)
print("IMAGE VALIDATION DATASET SPLITTING")
print("=" * 55)

print("\nOriginal distribution:")
print(df["class_name"].value_counts())

# First: separate training data (70%) and remaining data (30%)
train_df, remaining_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

# Second: divide remaining data equally into validation and test
validation_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    stratify=remaining_df["label"],
    random_state=42
)

# Save CSV files
train_df.to_csv(OUTPUT_DIR / "image_validation_train.csv", index=False)
validation_df.to_csv(
    OUTPUT_DIR / "image_validation_validation.csv",
    index=False
)
test_df.to_csv(OUTPUT_DIR / "image_validation_test.csv", index=False)

# Display split information
splits = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

print("\nSPLIT SUMMARY")

for name, split_df in splits.items():

    print(f"\n{name} images: {len(split_df)}")
    print(split_df["class_name"].value_counts())

print("\nCSV files saved inside:", OUTPUT_DIR)

print("=" * 55)
print("DATASET SPLITTING COMPLETED")
print("=" * 55)
