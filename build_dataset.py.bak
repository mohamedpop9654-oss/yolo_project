"""Build ONE clean merged YOLO dataset in ./MergedData.

Sources (whatever exists is used, the rest is skipped with a message):
  1. AllData_BACKUP   - money (class from file name) and pothole images
  2. MONEY_SRC        - original money folders (class from folder name)
  3. POTHOLE_SRC      - Roboflow pothole dataset

v2: (1) money images that only have a whole-image box get a TIGHT box found
automatically (check MergedData/_preview_boxes.jpg to verify), (2) synthetic
images now mix 1-3 objects per picture, include many small COINS (round mask),
shadows, noise and non-road backgrounds.

Extra step: synthetic images. Money images are pasted on road/pothole
backgrounds at random size/position/rotation, so the model learns to find
a note INSIDE a scene (not only full-frame close-ups). Train split only.

Run from the YOLO-Project folder:  python build_dataset.py
Safe to re-run: MergedData is deleted and rebuilt each time.
"""
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

BACKUP_SRC = Path("AllData_BACKUP")
MONEY_SRC = Path(r"E:\bank notes\archive\preprocessed")
POTHOLE_SRC = Path("datasets/Pothole-obj.v1i.yolov8")
OUT = Path("MergedData")

# Class 0 is the pothole, money classes follow in this order.
MONEY_FOLDERS = ["0.5 coin", "1", "1 coin", "5", "10", "10 new",
                 "20", "20 new", "50", "100", "200"]
NAMES = ["pothole", "half_pound_coin", "1_pound_note", "1_pound_coin",
         "5_pound", "10_pound", "10_pound_new", "20_pound", "20_pound_new",
         "50_pound", "100_pound", "200_pound"]
FOLDER_TO_ID = {f.lower(): i + 1 for i, f in enumerate(MONEY_FOLDERS)}

IMG_EXT = {".jpg", ".jpeg", ".png"}
FULL_BOX = (0.5, 0.5, 0.95, 0.95)  # whole-image box (used when no real box exists)
SPLIT_RATIOS = (0.8, 0.1, 0.1)     # train / valid / test (only for images with no known split)
KEEP_ORIGINAL_SPLITS = False         # keep Train/Valid/Test from the source folders (avoids leakage)
SPLIT_NAMES = {"train": "train", "valid": "valid", "val": "valid",
               "validate": "valid", "validation": "valid", "test": "test"}

# Synthetic composites
SYNTH_PER_IMAGE = 2     # composites per real banknote train image (before the cap)
COIN_SYNTH_PER_IMAGE = 6  # coins are small and hard: more composites each
MAX_SYNTH = 6000        # hard cap on total composites
COIN_IDS = {1, 3}       # half_pound_coin, 1_pound_coin
TIGHTEN_BOXES = True    # replace whole-image money boxes by a tight box when it can be found
CANVAS = 640            # composite image size (square)

random.seed(42)


# ----------------------------------------------------------------- helpers
def read_boxes(txt_path):
    """Return list of (x, y, w, h) from a YOLO *detection* label file.

    Lines that are not exactly 'cls x y w h' (e.g. polygons) are ignored,
    as are boxes outside 0..1.
    """
    boxes = []
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                x, y, w, h = (float(p) for p in parts[1:])
            except ValueError:
                continue
            if w <= 0 or h <= 0 or not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            boxes.append((x, y, min(w, 1.0), min(h, 1.0)))
    return boxes


def is_full_box(b):
    return all(abs(a - c) < 0.02 for a, c in zip(b, FULL_BOX))


def split_hint(img, root):
    """'train' / 'valid' / 'test' if the path under root says so, else None."""
    try:
        parts = img.relative_to(root).parts[:-1]
    except ValueError:
        return None
    for p in parts:
        if p.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[p.lower()]
    return None


def class_from_filename(name):
    """'0.5 coin_1.jpg' -> 1 ; '10_new_7.jpg' -> 6 ; returns None if unknown."""
    stem = Path(name).stem
    prefix = stem.rsplit("_", 1)[0] if "_" in stem else stem
    return FOLDER_TO_ID.get(prefix.replace("_", " ").strip().lower())


def fmt(cid, b):
    return f"{cid} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}"


def unique_path(folder, name):
    p = folder / name
    n = 1
    while p.exists():
        p = folder / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    return p


def tight_box(path):
    """Tight (cx, cy, w, h) of the object on a plain-ish background, or None if unsure."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    scale = 320 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    sh, sw = small.shape[:2]
    border = np.concatenate([small[:4].reshape(-1, 3), small[-4:].reshape(-1, 3),
                             small[:, :4].reshape(-1, 3), small[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0).astype(np.int16)
    diff = np.abs(small.astype(np.int16) - bg).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    frac = bw * bh / (sw * sh)
    if frac < 0.12 or frac > 0.97 or cv2.contourArea(c) / (bw * bh) < 0.5:
        return None
    pad = 0.02
    x0, y0 = max(0.0, x / sw - pad), max(0.0, y / sh - pad)
    x1, y1 = min(1.0, (x + bw) / sw + pad), min(1.0, (y + bh) / sh + pad)
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def save_preview(items):
    """Contact sheet of random money images with their boxes, to verify the labels by eye."""
    money = [it for it in items if it["cid"] > 0]
    random.shuffle(money)
    tiles = []
    for it in money[:24]:
        img = cv2.imread(str(it["img"]))
        if img is None:
            continue
        img = cv2.resize(img, (256, 256))
        for x, y, w, h in it["boxes"]:
            p1 = (int((x - w / 2) * 256), int((y - h / 2) * 256))
            p2 = (int((x + w / 2) * 256), int((y + h / 2) * 256))
            cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
        cv2.putText(img, NAMES[it["cid"]], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(img)
    if len(tiles) < 6:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros((256, 256, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(OUT / "_preview_boxes.jpg"), np.vstack(rows))


# ----------------------------------------------------------------- collect
def collect():
    """Return list of dicts: img, cid, boxes, split (split may be None)."""
    items, seen = [], set()
    stats = {"tight": 0, "full": 0}

    def add(img, cid, boxes, split):
        key = (cid, img.name.lower(), split)
        if key in seen:
            return
        seen.add(key)
        if TIGHTEN_BOXES and cid > 0 and len(boxes) == 1 and is_full_box(boxes[0]):
            tb = tight_box(img)
            if tb:
                boxes = [tb]
                stats["tight"] += 1
            else:
                stats["full"] += 1
        items.append({"img": img, "cid": cid, "boxes": boxes, "split": split})

    # 1) AllData_BACKUP
    if BACKUP_SRC.is_dir():
        for img in sorted(BACKUP_SRC.rglob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            split = split_hint(img, BACKUP_SRC)
            boxes = (read_boxes(img.parent.parent / "labels" / f"{img.stem}.txt")
                     or read_boxes(img.with_suffix(".txt")))
            if "pothole" in img.name.lower():
                if boxes:  # a pothole image without a real box is useless
                    add(img, 0, boxes, split)
                continue
            cid = class_from_filename(img.name)
            if cid is None and boxes and ".rf." in img.name.lower():
                add(img, 0, boxes, split)  # Roboflow pothole image (name has no class)
                continue
            if cid is None:
                print(f"WARNING: cannot get class from name, skipped: {img.name}")
                continue
            add(img, cid, boxes or [FULL_BOX], split)
    else:
        print("INFO: AllData_BACKUP not found")

    # 2) Original money folder: class from the class-folder name
    if MONEY_SRC.is_dir():
        for img in sorted(MONEY_SRC.rglob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            cid = FOLDER_TO_ID.get(img.parent.name.lower())
            if cid is None:
                continue
            add(img, cid, read_boxes(img.with_suffix(".txt")) or [FULL_BOX],
                split_hint(img, MONEY_SRC))
    else:
        print(f"INFO: money folder not found: {MONEY_SRC}")

    # 3) Roboflow pothole dataset (empty label file = real negative image)
    if POTHOLE_SRC.is_dir():
        for folder, split in (("train", "train"), ("valid", "valid"),
                              ("val", "valid"), ("test", "test")):
            img_dir = POTHOLE_SRC / folder / "images"
            if not img_dir.is_dir():
                continue
            for img in sorted(img_dir.iterdir()):
                if img.suffix.lower() in IMG_EXT:
                    add(img, 0, read_boxes(POTHOLE_SRC / folder / "labels" / f"{img.stem}.txt"), split)
    else:
        print(f"INFO: pothole folder not found: {POTHOLE_SRC}")

    print(f"money boxes: {stats['tight']} tightened, {stats['full']} kept whole-image")
    return items


def assign_splits(items):
    """Fill item['split'] where unknown; make sure every class has a valid set."""
    by_class = {}
    for it in items:
        by_class.setdefault(it["cid"], []).append(it)

    for group in by_class.values():
        random.shuffle(group)
        todo = [it for it in group if not (KEEP_ORIGINAL_SPLITS and it["split"])]
        n = len(todo)
        n_valid = max(1, round(n * SPLIT_RATIOS[1])) if n >= 3 else 0
        n_test = max(1, round(n * SPLIT_RATIOS[2])) if n >= 5 else 0
        for i, it in enumerate(todo):
            it["split"] = ("valid" if i < n_valid
                           else "test" if i < n_valid + n_test else "train")

        train = [it for it in group if it["split"] == "train"]
        if not any(it["split"] == "valid" for it in group) and len(train) >= 3:
            for it in train[:max(1, round(len(train) * 0.1))]:
                it["split"] = "valid"


# ------------------------------------------------------------------- write
def write_item(it, counts):
    img, cid, split = it["img"], it["cid"], it["split"]
    prefix = "pothole" if cid == 0 else f"money_{cid}"
    name = f"{prefix}_{img.name}".replace(" ", "_")
    dst = unique_path(OUT / split / "images", name)
    shutil.copy2(img, dst)
    (OUT / split / "labels" / f"{dst.stem}.txt").write_text(
        "".join(fmt(cid, b) + "\n" for b in it["boxes"])
    )
    counts[cid] += 1


# --------------------------------------------------------------- synthetic
def _overlaps(px, boxes):
    x0, y0, x1, y1 = px
    new_area = max(1.0, (x1 - x0) * (y1 - y0))
    for cx, cy, w, h in boxes:
        bx0, bx1 = (cx - w / 2) * CANVAS, (cx + w / 2) * CANVAS
        by0, by1 = (cy - h / 2) * CANVAS, (cy + h / 2) * CANVAS
        inter = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
        if inter > 0.2 * (bx1 - bx0) * (by1 - by0) or inter > 0.2 * new_area:
            return True
    return False


def _procedural_bg():
    """Random table / floor / cloth like background (so coins are not only on roads)."""
    base = np.array([random.randint(40, 215) for _ in range(3)], np.float32)
    low = cv2.resize(np.random.randint(-45, 45, (6, 6, 3)).astype(np.float32),
                     (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC)
    grain = np.random.normal(0, 6, (CANVAS, CANVAS, 3)).astype(np.float32)
    return Image.fromarray(np.clip(base + low + grain, 0, 255).astype(np.uint8))


def _load_object(item):
    img = Image.open(item["img"]).convert("RGB")
    real = next((b for b in item["boxes"] if not is_full_box(b)), None)
    if real:  # crop to the box so the paste contains only the object
        x, y, w, h = real
        x0, y0 = int((x - w / 2) * img.width), int((y - h / 2) * img.height)
        x1, y1 = int((x + w / 2) * img.width), int((y + h / 2) * img.height)
        if x1 - x0 > 8 and y1 - y0 > 8:
            img = img.crop((max(x0, 0), max(y0, 0), x1, y1))
    return img


def _object_rgba(img, coin):
    w = max(16, int(CANVAS * (random.uniform(0.07, 0.28) if coin else random.uniform(0.18, 0.60))))
    h = max(16, min(int(w * img.height / img.width), int(CANVAS * 0.9)))
    img = img.resize((w, h))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
    if coin:
        alpha = Image.new("L", img.size, 0)
        ImageDraw.Draw(alpha).ellipse((0, 0, img.width - 1, img.height - 1), fill=255)
        angle = random.uniform(0, 360)
    else:
        alpha = Image.new("L", img.size, 255)
        angle = random.uniform(-25, 25)
    rgba = img.convert("RGBA")
    rgba.putalpha(alpha)
    rgba = rgba.rotate(angle, expand=True)
    rgba = rgba.crop(rgba.getchannel("A").getbbox())
    rgba.thumbnail((CANVAS, CANVAS))
    rgba.putalpha(rgba.getchannel("A").filter(ImageFilter.GaussianBlur(0.8)))
    return rgba


def _paste(bg, rgba, px, py):
    if random.random() < 0.6:  # soft drop shadow
        shadow = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        shadow.putalpha(rgba.getchannel("A").point(lambda v: int(v * 0.35))
                        .filter(ImageFilter.GaussianBlur(3)))
        bg.paste(shadow, (px + 4, py + 6), shadow)
    bg.paste(rgba, (px, py), rgba)


def make_synth(first, money_pool, bg_item):
    """Return (PIL image, [label lines], [class ids]) or None."""
    if bg_item and random.random() < 0.65:
        bg = Image.open(bg_item["img"]).convert("RGB").resize((CANVAS, CANVAS))
        occupied = list(bg_item["boxes"])
    else:
        bg, occupied = _procedural_bg(), []
    lines = [fmt(0, b) for b in occupied]

    objs = [first] + random.sample(money_pool, min(len(money_pool), random.choice([0, 0, 1, 2])))
    cids = []
    for it in objs:
        cid = it["cid"]
        rgba = _object_rgba(_load_object(it), cid in COIN_IDS)
        for _ in range(12):
            px = random.randint(0, max(0, CANVAS - rgba.width))
            py = random.randint(0, max(0, CANVAS - rgba.height))
            box = (px, py, px + rgba.width, py + rgba.height)
            if not _overlaps(box, occupied):
                break
        else:
            continue
        nb = ((px + rgba.width / 2) / CANVAS, (py + rgba.height / 2) / CANVAS,
              rgba.width / CANVAS, rgba.height / CANVAS)
        _paste(bg, rgba, px, py)
        occupied.append(nb)
        lines.append(fmt(cid, nb))
        cids.append(cid)
    if not cids:
        return None

    if random.random() < 0.3:
        bg = bg.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.5)))
    bg = ImageEnhance.Brightness(bg).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.4:
        arr = np.asarray(bg, np.float32) + np.random.normal(0, random.uniform(3, 8), (CANVAS, CANVAS, 3))
        bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return bg, lines, cids


def add_synthetic(items, counts):
    train = [it for it in items if it["split"] == "train"]
    money = [it for it in train if it["cid"] > 0]
    backgrounds = [it for it in train if it["cid"] == 0]
    if not money:
        return 0
    if not backgrounds:
        print("INFO: no pothole train images - synthetic images use plain backgrounds")

    jobs = []
    for it in money:
        jobs += [it] * (COIN_SYNTH_PER_IMAGE if it["cid"] in COIN_IDS else SYNTH_PER_IMAGE)
    random.shuffle(jobs)
    made = 0
    for first in jobs[:MAX_SYNTH]:
        res = make_synth(first, money, random.choice(backgrounds) if backgrounds else None)
        if res is None:
            continue
        image, lines, cids = res
        name = f"synth_{made:05d}"
        image.save(OUT / "train" / "images" / f"{name}.jpg", quality=random.randint(70, 95))
        (OUT / "train" / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        for cid in cids:
            counts[cid] += 1
        made += 1
    return made


# -------------------------------------------------------------------- main
def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "valid", "test"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

    items = collect()
    if not any(it["cid"] > 0 for it in items):
        print("ERROR: no money images found. Check BACKUP_SRC / MONEY_SRC.")
    if not any(it["cid"] == 0 for it in items):
        print("WARNING: no pothole images found - pothole class will be empty")

    assign_splits(items)
    save_preview(items)
    counts = [0] * len(NAMES)
    for it in items:
        write_item(it, counts)
    n_synth = add_synthetic(items, counts)

    yaml_lines = [
        f"path: {OUT.resolve().as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        f"nc: {len(NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (OUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    print("\nImages per class (real + synthetic):")
    for i, n in enumerate(NAMES):
        print(f"  {i:>2} {n:<16} {counts[i]}")
    for split in ("train", "valid", "test"):
        print(f"{split}: {len(list((OUT / split / 'images').iterdir()))} images")
    print(f"synthetic composites: {n_synth}")
    print(f"\nDONE -> {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()