"""Trains the MONEY CLASSIFIER: looks at a cropped note/coin and names its value
(or says 'background'). The assistant uses it as a second opinion on every money
candidate, so a note is named correctly even when it is small or far away.

Data comes from MergedData (+ your camera samples in dataset_daily_v2):
  * every labelled note/coin is cropped (with some random margin)  -> its class
  * random patches that contain NO money (roads, floors, hands...)  -> 'background'
    (your N / H "mistake" frames from the assistant make this much stronger)

Run:  python train_cls.py        (takes minutes, not hours)
Result: runs/classify/train_cls/weights/best.pt  (smart_assistant.py loads it by itself)
"""
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
MERGED_DIR = BASE_DIR / "MergedData"
DAILY_DIR = BASE_DIR / "dataset_daily_v2"
OUT_DIR = BASE_DIR / "cls_data"
RUNS_DIR = BASE_DIR / "runs" / "classify"
BACKGROUND = "background"
IMG_EXT = {".jpg", ".jpeg", ".png"}
PATCHES_PER_IMAGE = 3
random.seed(1)


def read_labels(txt):
    rows = []
    if txt.exists():
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                try:
                    rows.append((int(p[0]), *(float(v) for v in p[1:])))
                except ValueError:
                    pass
    return rows


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(path))


def crop_box(img, row, margin):
    h, w = img.shape[:2]
    _, x, y, bw, bh = row
    m = margin * max(bw * w, bh * h)
    x1, y1 = int(max(0, (x - bw / 2) * w - m)), int(max(0, (y - bh / 2) * h - m))
    x2, y2 = int(min(w, (x + bw / 2) * w + m)), int(min(h, (y + bh / 2) * h + m))
    return img[y1:y2, x1:x2] if x2 - x1 > 8 and y2 - y1 > 8 else None


def free_patch(img, boxes, tries=12):
    """A random crop that does not touch any labelled object (so it is certainly not money)."""
    h, w = img.shape[:2]
    for _ in range(tries):
        s = int(random.uniform(0.10, 0.60) * min(h, w))
        if s < 24:
            continue
        x, y = random.randint(0, w - s), random.randint(0, h - s)
        if all(x + s <= (bx - bw / 2) * w or x >= (bx + bw / 2) * w or
               y + s <= (by - bh / 2) * h or y >= (by + bh / 2) * h for _, bx, by, bw, bh in boxes):
            return img[y:y + s, x:x + s]
    return None


def build_cls_dataset(merged=MERGED_DIR, daily=DAILY_DIR, out=OUT_DIR):
    names = yaml.safe_load((merged / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    n = 0
    for source, splits in ((merged, ("train", "valid", "test")), (daily, ("train", "valid"))):
        for split in splits:
            img_dir, lbl_dir = source / split / "images", source / split / "labels"
            if not img_dir.is_dir():
                continue
            target = "train" if split == "train" else "val"
            for path in sorted(img_dir.iterdir()):
                if path.suffix.lower() not in IMG_EXT:
                    continue
                img = imread(path)
                if img is None:
                    continue
                rows = read_labels(lbl_dir / f"{path.stem}.txt")
                money = [r for r in rows if r[0] > 0]
                for r in money:
                    for margin in ((0.05, 0.2) if target == "train" else (0.1,)):
                        crop = crop_box(img, r, margin)
                        if crop is not None:
                            n += 1
                            imwrite(out / target / names[r[0]] / f"{n:06d}.jpg", crop)
                            counts[names[r[0]]] = counts.get(names[r[0]], 0) + 1
                for r in rows:                       # potholes are not money either
                    if r[0] == 0:
                        crop = crop_box(img, r, 0.1)
                        if crop is not None:
                            n += 1
                            imwrite(out / target / BACKGROUND / f"{n:06d}.jpg", crop)
                for _ in range(PATCHES_PER_IMAGE if (money or not rows) else 1):
                    patch = free_patch(img, rows)
                    if patch is not None:
                        n += 1
                        imwrite(out / target / BACKGROUND / f"{n:06d}.jpg", patch)
    # keep 'background' from drowning the money classes
    for target in ("train", "val"):
        bg = sorted((out / target / BACKGROUND).glob("*.jpg"))
        sizes = [len(list(d.glob("*.jpg"))) for d in (out / target).iterdir()
                 if d.is_dir() and d.name != BACKGROUND]
        cap = max(60, int(3 * (sum(sizes) / max(1, len(sizes)))))
        for extra in random.sample(bg, max(0, len(bg) - cap)):
            extra.unlink()
    return names


def main():
    from ultralytics import YOLO
    if not (MERGED_DIR / "data.yaml").exists():
        raise SystemExit("MergedData not found. Run build_dataset.py first.")
    build_cls_dataset()
    print("\nImages per class (train):")
    for d in sorted((OUT_DIR / "train").iterdir()):
        print(f"  {d.name:<18} {len(list(d.glob('*.jpg')))}")
    print("Classes with no images cannot be recognised: collect them with collect_train.py\n")
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    model = YOLO("yolov8s-cls.pt")
    model.train(data=str(OUT_DIR), epochs=40, patience=10, imgsz=224, batch=32 if gpu else 16,
                workers=0, project=str(RUNS_DIR), name="train_cls", exist_ok=True,
                hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=15, translate=0.1, scale=0.4,
                fliplr=0.0, erasing=0.2)
    print(f"\nDONE. Model: {RUNS_DIR / 'train_cls' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
