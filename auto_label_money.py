import os

# مكان الداتا
ROOT = r"E:\bank notes\archive\preprocessed"

# ترتيب الكلاسات
classes = {
    "0.5 coin": 0,
    "1": 1,
    "1 coin": 2,
    "5": 3,
    "10": 4,
    "10 new": 5,
    "20": 6,
    "20 new": 7,
    "50": 8,
    "100": 9,
    "200": 10
}

# اللابل هيبقى واخد معظم الصورة
label = "0.5 0.5 0.95 0.95"

for split in ["Train", "Test", "Validate"]:

    split_path = os.path.join(ROOT, split)

    for folder in os.listdir(split_path):

        folder_path = os.path.join(split_path, folder)

        if not os.path.isdir(folder_path):
            continue

        class_id = classes[folder]

        for file in os.listdir(folder_path):

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                image_path = os.path.join(folder_path, file)

                txt_path = os.path.splitext(image_path)[0] + ".txt"

                with open(txt_path, "w") as f:
                    f.write(f"{class_id} {label}")

print("تم إنشاء جميع ملفات الـ Labels بنجاح")