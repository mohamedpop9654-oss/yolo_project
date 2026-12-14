"""Fine-tune the main model with MergedData + your daily camera samples.

Why: training on the daily samples ALONE (1 class, no background) makes the
model detect that class everywhere. Here we train on BOTH datasets, starting
from the already-trained best.pt, so it keeps everything it knew and also
learns the new camera images + the background (negative) images.

Run:  python train_daily.py
Result: runs/detect/train_final/weights/best.pt  (camera app picks it up)
"""
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "MergedData"
DAILY_DIR = BASE_DIR / "dataset_daily_v2"
RUNS_DIR = BASE_DIR / "runs" / "detect"

BASE_MODEL_CANDIDATES = [
    RUNS_DIR / "train_merged-4" / "weights" / "best.pt",
    BASE_DIR / "yolov8s.pt",
]


def count_split(split):
    img_dir = DAILY_DIR / split / "images"
    lbl_dir = DAILY_DIR / split / "labels"
    positives, negatives = 0, 0
    if not img_dir.is_dir():
        return 0, 0
    for img in img_dir.iterdir():
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.exists() and lbl.read_text().strip():
            positives += 1
        else:
            negatives += 1
    return positives, negatives


def main():
    merged_yaml = MERGED_DIR / "data.yaml"
    if not merged_yaml.exists():
        sys.exit("MergedData/data.yaml not found. Run build_dataset.py first.")
    if not (DAILY_DIR / "train" / "images").is_dir():
        sys.exit("No daily data. Run collect_train.py first.")

    pos, neg = count_split("train")
    print(f"[DAILY] train positives: {pos}  backgrounds: {neg}")
    if pos < 30:
        print("WARNING: less than 30 object images - collect more (different angles/light).")
    if neg < 50:
        print("WARNING: less than 50 background images - this is what stops false detections!")

    names = yaml.safe_load(merged_yaml.read_text(encoding="utf-8"))["names"]

    train_dirs = [str(MERGED_DIR / "train" / "images"), str(DAILY_DIR / "train" / "images")]
    val_dirs = [str(MERGED_DIR / "valid" / "images")]
    if (DAILY_DIR / "valid" / "images").is_dir():
        val_dirs.append(str(DAILY_DIR / "valid" / "images"))

    cfg = {
        "path": str(BASE_DIR),
        "train": [Path(p).as_posix() for p in train_dirs],
        "val": [Path(p).as_posix() for p in val_dirs],
        "nc": len(names),
        "names": names,
    }
    combined_yaml = DAILY_DIR / "data_combined.yaml"
    combined_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    base_model = next((p for p in BASE_MODEL_CANDIDATES if p.exists()), None)
    if base_model is None:
        sys.exit("No base model found (train_merged-4/weights/best.pt or yolov8s.pt).")
    print(f"[BASE MODEL] {base_model}")

    model = YOLO(str(base_model))
    model.train(
        data=str(combined_yaml),
        epochs=40,
        patience=15,
        imgsz=640,
        batch=8,
        workers=0,
        project=str(RUNS_DIR),
        name="train_final",
        exist_ok=True,
        # augmentation tuned for banknotes / webcam
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=10, translate=0.1, scale=0.5, perspective=0.0005,
        fliplr=0.0,          # mirrored banknote text is not realistic
        mosaic=1.0, close_mosaic=5,
    )
    print(f"\nDONE. Model: {RUNS_DIR / 'train_final' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()