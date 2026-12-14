"""Pro training: bigger model, higher resolution (coins are small), strong augmentation.

Uses MergedData (+ your camera samples from dataset_daily_v2, repeated 3x because
real camera images matter most). Run:  python train_pro.py
Optional: python train_pro.py yolov8s.pt     (smaller/faster model if your GPU is weak)

Result: runs/detect/train_pro/weights/best.pt  (smart_assistant.py picks it up first)
"""
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "MergedData"
DAILY_DIR = BASE_DIR / "dataset_daily_v2"
RUNS_DIR = BASE_DIR / "runs" / "detect"
DAILY_REPEAT = 3
IMG_EXT = {".jpg", ".jpeg", ".png"}


def images_in(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT) if folder.is_dir() else []


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "yolov8m.pt"
    merged_yaml = MERGED_DIR / "data.yaml"
    if not merged_yaml.exists():
        sys.exit("MergedData/data.yaml not found. Run build_dataset.py first.")
    names = yaml.safe_load(merged_yaml.read_text(encoding="utf-8"))["names"]

    train = images_in(MERGED_DIR / "train" / "images")
    daily = images_in(DAILY_DIR / "train" / "images")
    print(f"[DATA] merged train: {len(train)}   camera train: {len(daily)} (x{DAILY_REPEAT})")
    if len(daily) < 100:
        print("WARNING: few camera images - collect_train.py (press G for auto boxes) helps the most.")

    train_list = BASE_DIR / "train_list.txt"
    lines = [p.resolve().as_posix() for p in train] + \
            [p.resolve().as_posix() for p in daily] * DAILY_REPEAT
    train_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    val_dirs = [(MERGED_DIR / "valid" / "images").resolve().as_posix()]
    if (DAILY_DIR / "valid" / "images").is_dir():
        val_dirs.append((DAILY_DIR / "valid" / "images").resolve().as_posix())
    cfg = {"path": BASE_DIR.as_posix(), "train": train_list.as_posix(), "val": val_dirs,
           "nc": len(names), "names": names}
    data_yaml = BASE_DIR / "data_pro.yaml"
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False

    model = YOLO(base)
    model.train(
        data=str(data_yaml), epochs=120, patience=30, imgsz=960,
        batch=-1 if gpu else 2, workers=0, cos_lr=True,
        project=str(RUNS_DIR), name="train_pro", exist_ok=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.45,
        degrees=15, translate=0.15, scale=0.6, shear=2.0, perspective=0.0007,
        flipud=0.0, fliplr=0.0,            # mirrored banknote text is not realistic
        mosaic=1.0, mixup=0.1, close_mosaic=15,
    )

    metrics = model.val(data=str(data_yaml), split="val")
    print(f"\nmAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    weak = []
    print("Per-class mAP50-95:")
    for i, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index]):
        flag = "   <-- weak: collect more camera images" if m < 0.6 else ""
        print(f"  {int(i):>2} {names[int(i)]:<16} {m:.3f}{flag}")
    print(f"\nDONE. Model: {RUNS_DIR / 'train_pro' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
