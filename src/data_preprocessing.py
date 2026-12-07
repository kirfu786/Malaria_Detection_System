import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Dataset location
DATASET_PATH = Path(
    "data/malaria_dataset/cell_images"
)

OUTPUT_PATH = Path("data/splits")

classes = {
    "Parasitized": 1,
    "Uninfected": 0
}

# Collect image paths and labels
data = []

for class_name, label in classes.items():

    folder = DATASET_PATH / class_name

    for image_path in folder.glob("*.png"):

        data.append({
            "image_path": str(image_path.resolve()),
            "class_name": class_name,
            "label": label
        })

df = pd.DataFrame(data)

print("Total images:", len(df))

# First split: 70% training, 30% remaining
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

# Create output directory
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Save CSV files
train_df.to_csv(OUTPUT_PATH / "train.csv", index=False)
val_df.to_csv(OUTPUT_PATH / "validation.csv", index=False)
test_df.to_csv(OUTPUT_PATH / "test.csv", index=False)

print("\nDATASET SPLITTING COMPLETED")

print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTraining distribution:")
print(train_df["class_name"].value_counts())

print("\nValidation distribution:")
print(val_df["class_name"].value_counts())

print("\nTesting distribution:")
print(test_df["class_name"].value_counts())
