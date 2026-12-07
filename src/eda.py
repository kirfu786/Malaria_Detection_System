
import os
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# Dataset location
DATASET_PATH = Path(
    "data/malaria_dataset/cell_images"
)

classes = ["Parasitized", "Uninfected"]

# 1. Count images
print("DATASET DISTRIBUTION")

for class_name in classes:
    folder = DATASET_PATH / class_name

    images = list(folder.glob("*.png"))

    print(f"{class_name}: {len(images)} images")

# 2. Display sample images
fig, axes = plt.subplots(2, 5, figsize=(14, 6))

for row, class_name in enumerate(classes):

    folder = DATASET_PATH / class_name

    images = list(folder.glob("*.png"))[:5]

    for col, image_path in enumerate(images):

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        axes[row, col].imshow(image)
        axes[row, col].axis("off")

        if col == 0:
            axes[row, col].set_ylabel(
                class_name, fontsize=11
            )

plt.suptitle("Malaria Blood Cell Image Samples")
plt.tight_layout()
plt.show()

# 3. Image dimension analysis
dimensions = Counter()

for class_name in classes:

    folder = DATASET_PATH / class_name

    for image_path in folder.glob("*.png"):

        image = cv2.imread(str(image_path))

        if image is not None:
            height, width, channels = image.shape
            dimensions[(height, width, channels)] += 1

print("\nIMAGE DIMENSIONS")

for dimension, count in dimensions.most_common(10):
    print(dimension, ":", count)

# 4. Check corrupted images
corrupted = []

for class_name in classes:

    folder = DATASET_PATH / class_name

    for image_path in folder.glob("*.png"):

        image = cv2.imread(str(image_path))

        if image is None:
            corrupted.append(str(image_path))

print("\nCORRUPTED IMAGE COUNT:", len(corrupted))
# 5. Class distribution visualization

class_counts = []

for class_name in classes:
    folder = DATASET_PATH / class_name
    count = len(list(folder.glob("*.png")))
    class_counts.append(count)

plt.figure(figsize=(7, 5))

plt.bar(classes, class_counts)

plt.title("Malaria Dataset Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Images")

for i, count in enumerate(class_counts):
    plt.text(i, count + 100, str(count), ha="center")

plt.tight_layout()
plt.show()
print("\nEDA COMPLETED!")
