import os
import shutil

# المصدر
SOURCE = r"E:\bank notes\archive\preprocessed"

# المكان اللي هيتجمع فيه الداتا
DEST = r"C:\Users\LOQ\OneDrive\Desktop\YOLO-Project\AllData"

count = 0

for split in ["Train", "Test", "Validate"]:

    src_labels = os.path.join(SOURCE, split)

    dst_labels = os.path.join(DEST, split, "labels")

    os.makedirs(dst_labels, exist_ok=True)

    for root, dirs, files in os.walk(src_labels):
        for file in files:
            if file.endswith(".txt"):
                shutil.copy2(
                    os.path.join(root, file),
                    os.path.join(dst_labels, file)
                )
                count += 1

print(f"تم نسخ {count} ملف Labels بنجاح")