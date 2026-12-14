from ultralytics import YOLO
from pathlib import Path

# الموديل اللي اتدرب
MODEL = r"runs\detect\runs\detect\train_money_fixed\weights\best.pt"

# مكان صور الفلوس
ROOT = Path(r"E:\bank notes\archive\preprocessed")

# أقل confidence نقبله
CONF = 0.5

model = YOLO(MODEL)

for split in ["Train", "Test", "Valid"]:
    split_path = ROOT / split

    if not split_path.exists():
        continue

    for folder in split_path.iterdir():
        if not folder.is_dir():
            continue

        for image_path in folder.iterdir():

            if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            # تشغيل الموديل على الصورة
            results = model.predict(
                source=str(image_path),
                conf=CONF,
                verbose=False
            )

            result = results[0]

            # ملف الـ YOLO label
            txt_path = image_path.with_suffix(".txt")

            with open(txt_path, "w") as f:

                for box in result.boxes:
                    cls = int(box.cls[0])
                    x, y, w, h = box.xywhn[0].tolist()

                    f.write(
                        f"{cls} {x} {y} {w} {h}\n"
                    )

            print(f"LABELED: {image_path}")

print("DONE!")