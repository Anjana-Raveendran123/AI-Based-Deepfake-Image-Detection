
import os
import random
import shutil

random.seed(42)

classes = ["Fake", "Real"]
validation_ratio = 0.20

for class_name in classes:
    source = os.path.join("Dataset", "Train", class_name)
    destination = os.path.join("Dataset", "Validation", class_name)

    if not os.path.isdir(source):
        raise FileNotFoundError(f"Missing folder: {source}")

    os.makedirs(destination, exist_ok=True)

    images = [
        f for f in os.listdir(source)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    random.shuffle(images)

    if len(images) < 2:
        raise ValueError(f"Not enough images in {source}")

    count = max(1, int(len(images) * validation_ratio))

    for image in images[:count]:
        shutil.move(
            os.path.join(source, image),
            os.path.join(destination, image)
        )

    print(f"{class_name}: Moved {count} images to Validation")

print("Dataset splitting completed!")
