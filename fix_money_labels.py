import os

DATASET = r"C:\Users\LOQ\OneDrive\Desktop\YOLO-Project\AllData"

count = 0

for split in ["train", "valid", "test"]:
    labels_path = os.path.join(DATASET, split, "labels")

    if not os.path.exists(labels_path):
        continue

    for file in os.listdir(labels_path):
        if not file.endswith(".txt"):
            continue

        file_path = os.path.join(labels_path, file)

        with open(file_path, "r") as f:
            lines = f.readlines()

        new_lines = []

        for line in lines:
            parts = line.strip().split()

            if len(parts) != 5:
                new_lines.append(line)
                continue

            class_id = int(parts[0])

            # لو الملف بتاع الفلوس نزود رقم الكلاس +1
            # ملفات الحفر هتفضل كما هي لأنها مش بأسماء العملات
            money_keywords = [
                "0.5", "1 coin", "1_", "5", "10", "10 new",
                "20", "20 new", "50", "100", "200"
            ]

            lower_name = file.lower()

            is_money = (
                "coin" in lower_name or
                "new" in lower_name or
                lower_name.startswith("100") or
                lower_name.startswith("200") or
                lower_name.startswith("50") or
                lower_name.startswith("20") or
                lower_name.startswith("10") or
                lower_name.startswith("5") or
                lower_name.startswith("1") or
                lower_name.startswith("0.5")
            )

            if is_money:
                class_id += 1

            parts[0] = str(class_id)
            new_lines.append(" ".join(parts) + "\n")

        with open(file_path, "w") as f:
            f.writelines(new_lines)

        count += 1

print(f"تم تعديل {count} ملف بنجاح.")