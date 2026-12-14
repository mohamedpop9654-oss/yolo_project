import os
import shutil

source = r"E:\bank notes\archive\preprocessed"
destination = os.path.join(os.getcwd(), "AllData")

splits = {
    "Train": "train",
    "Validate": "valid",
    "Test": "test"
}

for old_split, new_split in splits.items():
    src_split = os.path.join(source, old_split)

    dst_images = os.path.join(destination, new_split, "images")
    dst_labels = os.path.join(destination, new_split, "labels")

    os.makedirs(dst_images, exist_ok=True)
    os.makedirs(dst_labels, exist_ok=True)

    for class_folder in os.listdir(src_split):
        class_path = os.path.join(src_split, class_folder)

        if not os.path.isdir(class_path):
            continue

        for file in os.listdir(class_path):
            src_file = os.path.join(class_path, file)

            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.copy2(src_file, os.path.join(dst_images, file))

            elif file.lower().endswith(".txt"):
                shutil.copy2(src_file, os.path.join(dst_labels, file))

print("Done ✅")