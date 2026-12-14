"""Daily training collector (v3) - TIGHT boxes for banknotes AND coins, almost automatic.

Best way to teach the model (especially COINS):
  1. Put a plain surface under the camera (white paper / table), NOTHING on it.
  2. Press G  -> grabs the empty surface. Auto-box is now ON.
  3. Put ONE coin/note on the surface (hands out of the picture) -> a GREEN box
     appears tightly around it. Press A for auto-capture, then turn / flip / move it
     and change the light slowly. 100-200 images per class is a good target.
  4. Press M for BACKGROUND mode and record 150+ images WITHOUT money
     (room, hands, table, floor, phone, keys...). This stops false detections.

Keys (click on the camera window first):
  SPACE  save one sample          A  auto-capture every 0.4 s
  G      grab empty background    T  toggle box: AUTO <-> GUIDE
  M      mode OBJECT <-> BACKGROUND
  R      draw the box by hand     C  change class
  Q      quit

Output: dataset_daily_v2/{train,valid}/{images,labels}  (used by train_pro.py)
"""
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
MERGED_YAML = BASE_DIR / "MergedData" / "data.yaml"
OUT_DIR = BASE_DIR / "dataset_daily_v2"
CAMERA_INDEX = 0
BURST_INTERVAL = 0.4
VAL_PROBABILITY = 0.15
random.seed(7)

FONT = cv2.FONT_HERSHEY_SIMPLEX
YELLOW, GREEN, RED, WHITE = (0, 255, 255), (0, 200, 0), (0, 0, 255), (255, 255, 255)


def load_names():
    if not MERGED_YAML.exists():
        sys.exit(f"Not found: {MERGED_YAML}. Run build_dataset.py first.")
    names = yaml.safe_load(MERGED_YAML.read_text(encoding="utf-8"))["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def pick_class(names):
    print("\nClasses:")
    for i, n in enumerate(names):
        print(f"  {i:>2}  {n}")
    while True:
        raw = input("Class number: ").strip()
        if raw.isdigit() and int(raw) < len(names):
            return int(raw)
        print("Invalid number, try again.")


def guide_box(w, h, coin):
    """Fixed guide: small square for coins, banknote shape (2.2:1) for notes."""
    if coin:
        side = int(min(w, h) * 0.22)
        x1, y1 = (w - side) // 2, (h - side) // 2
        return (x1, y1, x1 + side, y1 + side)
    bw = int(w * 0.55)
    bh = int(bw / 2.2)
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    return (x1, y1, x1 + bw, y1 + bh)


def auto_box(frame, ref):
    """Tight box around whatever differs from the empty background, or None."""
    h, w = frame.shape[:2]
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (7, 7), 0), ref).max(axis=2)
    _, mask = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    frac = bw * bh / (w * h)
    if frac < 0.002 or frac > 0.6:
        return None
    if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
        return None  # touches the border: probably a hand / arm or a cut-off object
    pad = int(0.01 * max(bw, bh))
    return (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))


def save_sample(frame, class_id, box):
    split = "valid" if random.random() < VAL_PROBABILITY else "train"
    img_dir = OUT_DIR / split / "images"
    lbl_dir = OUT_DIR / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    tag = "bg" if class_id is None else f"c{class_id}"
    stem = f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)

    if class_id is None:
        text = ""  # empty label file = background image
    else:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        text = (f"{class_id} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
    (lbl_dir / f"{stem}.txt").write_text(text, encoding="utf-8")


def put(img, text, pos, color=WHITE, scale=0.65):
    cv2.putText(img, text, pos, FONT, scale, (0, 0, 0), 4)
    cv2.putText(img, text, pos, FONT, scale, color, 2)


def main():
    names = load_names()
    class_id = pick_class(names)

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not cap.isOpened():
        sys.exit("Error: Camera could not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counts = {"object": 0, "background": 0}
    mode, auto, last_auto = "object", False, 0.0
    ref, use_auto, custom_box = None, False, None
    msg, msg_until = "", 0.0

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: Could not read camera frame")
            break
        h, w = frame.shape[:2]
        coin = "coin" in names[class_id]

        box, source = None, "guide"
        if mode == "object":
            if use_auto and ref is not None:
                box, source = auto_box(frame, ref), "auto"
            elif custom_box:
                box, source = custom_box, "manual"
            else:
                box = guide_box(w, h, coin)

        display = frame.copy()
        if box:
            cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]),
                          GREEN if source == "auto" else YELLOW, 2)
        color = GREEN if mode == "object" else RED
        put(display, f"MODE: {mode.upper()} | class: {names[class_id]} | box: "
            f"{'AUTO' if use_auto and ref is not None else 'GUIDE/MANUAL'} | auto-save: "
            f"{'ON' if auto else 'off'}", (10, 30), color, 0.55)
        put(display, f"saved objects: {counts['object']}   backgrounds: {counts['background']}",
            (10, 60), WHITE, 0.6)
        if mode == "object" and use_auto and ref is not None and box is None:
            put(display, "NO OBJECT FOUND (hands out of view? press G on an empty surface)",
                (10, 90), RED, 0.55)
        if time.time() < msg_until:
            put(display, msg, (10, 120), YELLOW, 0.6)
        put(display, "SPACE save | A auto | G background | T box | M mode | R draw | C class | Q quit",
            (10, h - 15), WHITE, 0.5)
        cv2.imshow("Collector", display)

        key = cv2.waitKey(1) & 0xFF
        do_save = key == ord(" ")
        if auto and time.time() - last_auto >= BURST_INTERVAL:
            do_save = True
            last_auto = time.time()

        if do_save:
            if mode == "object":
                if box is None:
                    msg, msg_until = "Nothing saved: no object box", time.time() + 1.5
                else:
                    save_sample(frame, class_id, box)
                    counts["object"] += 1
            else:
                save_sample(frame, None, None)
                counts["background"] += 1
        elif key == ord("m"):
            mode = "background" if mode == "object" else "object"
        elif key == ord("a"):
            auto = not auto
            last_auto = time.time()
        elif key == ord("g"):
            ref = cv2.GaussianBlur(frame, (7, 7), 0)
            use_auto = True
            msg, msg_until = "Background grabbed - auto box ON", time.time() + 2
        elif key == ord("t"):
            use_auto = not use_auto and ref is not None
        elif key == ord("r"):
            x, y, bw, bh = cv2.selectROI("Collector", frame, False)
            if bw > 5 and bh > 5:
                custom_box = (int(x), int(y), int(x + bw), int(y + bh))
                use_auto = False
        elif key == ord("c"):
            auto = False
            class_id = pick_class(names)
            custom_box = None
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. objects: {counts['object']}  backgrounds: {counts['background']}")
    print(f"Saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
