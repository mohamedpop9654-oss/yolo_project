"""apply_fixes.py - run ONCE from the YOLO-Project folder:   py apply_fixes.py

What it does (a backup *.bak is made first; nothing is written if any step fails):
  1. smart_assistant.py : adds the full Egyptian-money support + safety fixes (see report).
  2. build_dataset.py   : takes the class list from egp_catalog.py (needs egp_catalog.py next to it).
  3. .gitignore         : stops faces.json / wallet.json / settings.json (private data) from reaching git.
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "EGP v7 overrides"

BLOCK = r'''# ======================= EGP v7 overrides (added by apply_fixes.py) =========
# Everything below REPLACES the older definitions above (Python uses the last one).
# It adds: all Egyptian denominations (old/new/polymer, piastres, 2-pound coin),
# canonical counting, quarter-pound maths, safer camera/voice/face handling.
from egp_catalog import (canon_key, money_value as _cat_value, is_coin as _cat_is_coin,
                         missing_denominations, DENOM_AR)

DETECT_POTHOLES = True            # potholes were silently ignored before; set False to disable
MAX_AUTO_FACES = 8                # never auto-save more than this many "familiar people"
NO_MONEY_PHRASE = "لا أرى نقوداً، قرّب الورقة من الكاميرا وامسكها ثابتة في مكان مضاء"


def money_value(name):
    return _cat_value(name)


def is_coin(name):
    return _cat_is_coin(name)


def merge_items(items):
    """Any class names -> canonical keys ('10_pound_new' + '10_pound' -> '10_note')."""
    out = {}
    for n, c in (items or {}).items():
        k = canon_key(n)
        if k and int(c) > 0:
            out[k] = out.get(k, 0) + int(c)
    return out


def items_total(items):
    return sum((money_value(n) or 0) * c for n, c in merge_items(items).items())


def total_phrase(total):
    total = round(total * 4) / 4
    whole = int(total)
    frac = round(total - whole, 2)
    if whole == 0:
        return {0.25: "ربع جنيه", 0.5: "نصف جنيه", 0.75: "ثلاثة أرباع الجنيه"}.get(frac, "صفر جنيه")
    word = _pound_word(whole) if whole in (1, 2) else f"{num_to_ar(whole)} {_pound_word(whole)}"
    tail = {0.25: "وربع", 0.5: "ونصف", 0.75: "وثلاثة أرباع"}.get(frac)
    if not tail:
        return word
    return f"جنيه {tail}" if whole == 1 else f"{word} {tail}"


def money_phrase(name):
    v = money_value(name)
    if v is None:
        return str(name)
    return DENOM_AR.get(v) or total_phrase(v)


def _count_phrase(count, p, coin):
    if coin:
        if count == 1:
            return f"عملة معدنية من فئة {p}"
        if count == 2:
            return f"عملتان معدنيتان من فئة {p}"
        if count <= 10:
            return f"{num_to_ar(count)} عملات معدنية من فئة {p}"
        return f"{num_to_ar(count)} عملة معدنية من فئة {p}"
    if count == 1:
        return f"ورقة من فئة {p}"
    if count == 2:
        return f"ورقتان من فئة {p}"
    if count <= 10:
        return f"{num_to_ar(count)} ورقات من فئة {p}"
    return f"{num_to_ar(count)} ورقة من فئة {p}"


def items_phrases(items):
    merged = merge_items(items)
    return [_count_phrase(c, money_phrase(k), is_coin(k))
            for k, c in sorted(merged.items(), key=lambda kv: (money_value(kv[0]), kv[0]))]


_parse_amount_pounds = parse_amount


def parse_amount(text):
    """Like before, but 'خمسة وعشرين قرش' = 0.25 and '5 جنيه و 50 قرش' = 5.5 (was 25 / 5)."""
    if re.search(r"قرش|قروش", text):
        m = re.search(r"جني\w*", text)
        if m:
            pounds = _parse_amount_pounds(text[:m.start()]) or 0
            piastres = _parse_amount_pounds(text[m.end():]) or 0
            return (pounds + piastres / 100.0) or None
        v = _parse_amount_pounds(text)
        return v / 100.0 if v else None
    return _parse_amount_pounds(text)


DENOMS = [(200, "200_note"), (100, "100_note"), (50, "50_note"), (20, "20_note"),
          (10, "10_note"), (5, "5_note"), (1, "1_coin"), (0.5, "0.5_coin"), (0.25, "0.25_coin")]


def break_amount(amount):
    """50.75 -> {'50_note': 1, '0.5_coin': 1, '0.25_coin': 1} (fewest notes/coins)."""
    left, out = round(amount * 4) / 4, {}
    for value, name in DENOMS:
        n = int(left // value)
        if n:
            out[name] = n
            left -= n * value
    return out


class Wallet:
    """The pocket, counted by canonical denomination, with undo history."""

    def __init__(self):
        self.items, self.history = {}, []
        try:
            if WALLET_FILE.exists():
                data = json.loads(WALLET_FILE.read_text(encoding="utf-8"))
                raw = data["items"] if isinstance(data.get("items"), dict) else data
                self.items = merge_items(raw)          # also merges old '200' + '200_pound'
                self.history = list(data.get("history", [])) if "items" in data else []
        except Exception:
            self.items, self.history = {}, []

    def _save(self):
        try:
            WALLET_FILE.write_text(json.dumps({"items": self.items, "history": self.history[-200:]},
                                              ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _log(self, op, amount, before):
        self.history.append({"t": datetime.now().isoformat(timespec="seconds"),
                             "op": op, "amount": amount, "before": before})

    def add(self, items):
        items = merge_items(items)
        before = dict(self.items)
        for n, c in items.items():
            self.items[n] = self.items.get(n, 0) + c
        self._log("add", items_total(items), before)
        self._save()

    def add_amount(self, amount):
        self.add(break_amount(amount))

    def remove(self, items):
        items = merge_items(items)
        before = dict(self.items)
        for n, c in items.items():
            left = self.items.get(n, 0) - c
            if left > 0:
                self.items[n] = left
            else:
                self.items.pop(n, None)
        self._log("remove", items_total(items), before)
        self._save()

    def pay(self, amount):
        """Spend `amount` with the notes/coins you hold (change comes back). None if not enough."""
        need = int(round(amount * 4))
        notes = []
        for name, count in self.items.items():
            v = money_value(name)
            if v:
                notes += [(name, int(round(v * 4)))] * count
        reach = {0: None}
        for i, (_, u) in enumerate(notes):
            for s0 in list(reach):
                if s0 + u not in reach:
                    reach[s0 + u] = (s0, i)
        best = min((x for x in reach if x >= need), default=None)
        if best is None:
            return None
        before = dict(self.items)
        paid, x = {}, best
        while x:
            prev, i = reach[x]
            name = notes[i][0]
            paid[name] = paid.get(name, 0) + 1
            x = prev
        for name, c in paid.items():
            left = self.items.get(name, 0) - c
            if left > 0:
                self.items[name] = left
            else:
                self.items.pop(name, None)
        change = break_amount((best - need) / 4) if best > need else {}
        for name, c in change.items():
            self.items[name] = self.items.get(name, 0) + c
        self._log("remove", amount, before)
        self._save()
        return paid, change

    def clear(self):
        self._log("clear", self.total(), dict(self.items))
        self.items = {}
        self._save()

    def total(self):
        return items_total(self.items)

    def undo(self):
        if not self.history:
            return False
        self.items = merge_items(self.history.pop()["before"])
        self._save()
        return True

    def spent_today(self):
        today = datetime.now().date().isoformat()
        return sum(h["amount"] for h in self.history
                   if h["op"] == "remove" and h["t"].startswith(today))

    def history_phrases(self, n=3):
        out = []
        for h in reversed(self.history[-n:]):
            if h["op"] == "add":
                out.append(f"أضفت {total_phrase(h['amount'])}")
            elif h["op"] == "remove":
                out.append(f"أنفقت {total_phrase(h['amount'])}")
            else:
                out.append("أفرغت الجيب")
        return out


def money_label(name, conf):
    value = money_value(name)
    unit = f"{value * 100:g} PT" if value < 1 else f"{value:g} EGP"
    return f"{unit}{' COIN' if is_coin(name) else ''}  {conf * 100:.0f}%"


def verify_money(model, frame, key, box, need):
    """Zoomed re-check; the class only has to match the canonical denomination."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad = 0.6 * max(x2 - x1, y2 - y1)
    crop = frame[int(max(0, y1 - pad)):int(min(h, y2 + pad)), int(max(0, x1 - pad)):int(min(w, x2 + pad))]
    if crop.size == 0:
        return False
    scale = min(6.0, 640.0 / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    with MODEL_LOCK:
        res = model(crop, conf=0.25, iou=0.5, agnostic_nms=True, max_det=5, **infer_kwargs(640))[0]
    return any(canon_key(model.names[int(b.cls[0])]) == key and float(b.conf[0]) >= need
               for b in res.boxes)


def detect_custom(model, frame, profile):
    """-> (accepted detections keyed by CANONICAL denomination, rejected list, diagnosis)."""
    h, w = frame.shape[:2]
    frame_area = h * w
    with MODEL_LOCK:
        res = model(frame, conf=0.15, iou=0.5, agnostic_nms=True, max_det=20,
                    **infer_kwargs(CUSTOM_IMGSZ))[0]
    cands, rejected, raw, potholes = [], [], [], []
    for b in res.boxes:
        name = model.names[int(b.cls[0])]
        conf = float(b.conf[0])
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        box = (x1, y1, x2, y2)
        frac = (x2 - x1) * (y2 - y1) / frame_area
        if name == "pothole":
            if DETECT_POTHOLES and conf >= POTHOLE_CONF and MIN_BOX_FRAC <= frac <= 0.6:
                potholes.append((conf, box))
            continue
        key = canon_key(name)
        if key is None:
            continue
        coin = is_coin(key)
        if conf < (profile["coin"] if coin else profile["note"]):
            rejected.append((key, conf, box, "low"))
            raw.append((conf, key, frac, "confidence too low"))
        elif frac > MAX_BOX_FRAC or frac < (MIN_COIN_FRAC if coin else MIN_BOX_FRAC):
            rejected.append((key, conf, box, "size"))
            raw.append((conf, key, frac, "box size rejected"))
        else:
            cands.append((conf, key, box, frac))
    cands.sort(reverse=True)
    dets = defaultdict(list)
    for i, (conf, key, box, frac) in enumerate(cands):
        if conf >= profile["sure"]:
            status = "ACCEPTED"
        elif i < 4 and verify_money(model, frame, key, box, profile["verify_need"]):
            status = "ACCEPTED (zoom check)"
        else:
            rejected.append((key, conf, box, "unverified"))
            raw.append((conf, key, frac, "failed zoom check"))
            continue
        dets[key].append((conf, box))
        raw.append((conf, key, frac, status))
    if potholes:
        dets["pothole"] = sorted(potholes, reverse=True)[:3]
    diag = ""
    if raw:
        conf, key, frac, status = max(raw)
        diag = f"best candidate: {key} {conf:.2f} size={frac:.4f} -> {status}"
    return dets, rejected[:10], diag


def deep_scan(model, frame):
    """Slow, accurate count for ONE frame: big input + test-time augmentation."""
    with MODEL_LOCK:
        res = model(frame, conf=0.30, iou=0.5, agnostic_nms=True, max_det=30,
                    augment=True, **infer_kwargs(DEEP_IMGSZ))[0]
    items = defaultdict(int)
    for b in res.boxes:
        key = canon_key(model.names[int(b.cls[0])])
        if key is None:
            continue
        if float(b.conf[0]) >= (DEEP_CONF_COIN if is_coin(key) else DEEP_CONF_NOTE):
            items[key] += 1
    return dict(items)


_original_load_custom_model = load_custom_model


def load_custom_model():
    model = _original_load_custom_model()
    missing = missing_denominations(model.names.values())
    if missing:
        print("[MONEY] WARNING: this model was never trained on: " + ", ".join(missing) +
              "\n        Collect photos (collect_train.py) and retrain (build_dataset.py, train_pro.py).")
    return model


class Camera(Camera):
    """Survives short camera glitches (USB hiccups) instead of quitting on the first bad frame."""
    MAX_FAILS = 45

    def _reopen(self):
        try:
            self.cap.release()
            backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as e:
            print(f"[CAMERA] reopen failed: {e}")

    def run(self):
        fails = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                time.sleep(0.03)
                if fails == self.MAX_FAILS // 2:
                    self._reopen()
                if fails >= self.MAX_FAILS:
                    self.failed = True
                    break
                continue
            fails = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self.lock:
                self.frame, self.n = frame, self.n + 1


class Speaker(Speaker):
    """If speech cannot be generated (no internet), play a warning beep instead of silence."""

    def ensure(self, text):
        path = super().ensure(text)
        if path is None:
            now = time.time()
            if now - getattr(self, "_last_beep", 0.0) > 15:
                self._last_beep = now
                try:
                    import winsound
                    winsound.Beep(500, 250)
                    winsound.Beep(350, 350)
                except Exception:
                    pass
        return path


class FaceEngine(FaceEngine):
    def setup(self):
        super().setup()
        if self.ok:
            self.dedupe()

    def dedupe(self):
        """faces.json had dozens of identical 'familiar person N' entries - merge them."""
        order = sorted(self.db, key=lambda n: (n.startswith(AUTO_NAME), n))
        kept, dropped = {}, 0
        for name in order:
            feats = self.db[name]
            dup = False
            if name.startswith(AUTO_NAME):
                for kf in kept.values():
                    s = max(self.rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE)
                            for a in feats[:3] for b in kf[:3])
                    if s >= 0.6:
                        dup = True
                        break
            if dup:
                dropped += 1
            else:
                kept[name] = feats
        if dropped:
            with self.lock:
                self.db = kept
            self._save()
            print(f"[FACE] removed {dropped} duplicate 'familiar person' entries")

    def observe(self, feats, now):
        if not (AUTO_SAVE and self.ok):
            return
        for feat in feats:
            best, best_s = None, 0.0
            for c in self.clusters:
                sim = self.rec.match(feat, c["feat"], cv2.FaceRecognizerSF_FR_COSINE)
                if sim > best_s:
                    best, best_s = c, sim
            if best is not None and best_s >= FACE_MATCH:
                best["n"] += 1
                best["last"] = now
                best["feat"] = feat.copy()
                best["feats"] = (best["feats"] + [feat.copy()])[-8:]
            elif len(self.clusters) < 12:
                self.clusters.append(dict(feat=feat.copy(), feats=[feat.copy()], n=1, first=now, last=now))
        for c in list(self.clusters):
            if c["n"] >= AUTO_SAVE_HITS and c["last"] - c["first"] >= AUTO_SAVE_SECS:
                self.clusters.remove(c)
                who, _ = self.identify(c["feat"])
                if who or sum(1 for n in self.db if n.startswith(AUTO_NAME)) >= MAX_AUTO_FACES:
                    continue                      # already known / too many auto entries
                name = self._auto_name()
                self.add(name, c["feats"])
                self.events.append(name)
                print(f"[FACE] saved a familiar person as '{name}'")
            elif now - c["last"] > 90:
                self.clusters.remove(c)


'''


def fail(msg):
    sys.exit(f"STOPPED - nothing was changed.\n{msg}")


def patch_assistant(text):
    if MARK in text:
        print("smart_assistant.py: already patched, skipped")
        return text
    marker = 'WIN = "Smart Visual Assistant"'
    if text.count(marker) != 1:
        fail("smart_assistant.py: cannot find the 'WIN = ...' line (is this the v6 file?)")
    if text.count("amt = round(amt * 2) / 2") != 2:
        fail("smart_assistant.py: expected 2 'round(amt * 2) / 2' lines (is this the v6 file?)")
    text = text.replace("amt = round(amt * 2) / 2", "amt = round(amt * 4) / 4")   # quarter pounds
    return text.replace(marker, BLOCK + "\n" + marker)


def patch_dataset(text):
    if "egp_catalog" in text:
        print("build_dataset.py: already patched, skipped")
        return text
    pat = re.compile(r"# Class 0 is the pothole.*?FOLDER_TO_ID = \{[^\n]*\n", re.S)
    if not pat.search(text) or "COIN_IDS = {1, 3}" not in text:
        fail("build_dataset.py: cannot find the class list / COIN_IDS lines (is this the v2 file?)")
    text = pat.sub("from egp_catalog import CLASS_NAMES as NAMES, FOLDER_TO_ID  # single source of truth\n", text, count=1)
    return re.sub(r"COIN_IDS = \{1, 3\}[^\n]*",
                  'COIN_IDS = {i for i, n in enumerate(NAMES) if "coin" in n}  # every coin class', text, count=1)


def patch_gitignore(text):
    add = ["faces.json", "wallet.json", "settings.json", "assistant.log",
           "data_pro.yaml", "train_list.txt", "dataset_daily_v2/"]
    have = set(text.split())
    missing = [a for a in add if a not in have]
    return text + ("" if text.endswith("\n") or not text else "\n") + "\n".join(missing) + ("\n" if missing else "")


def main():
    if not (HERE / "egp_catalog.py").exists():
        fail("egp_catalog.py must be in the same folder as this script.")
    jobs = [("smart_assistant.py", patch_assistant), ("build_dataset.py", patch_dataset),
            (".gitignore", patch_gitignore)]
    results = []
    for name, fn in jobs:
        p = HERE / name
        if not p.exists():
            fail(f"{name} not found in {HERE}")
        old = p.read_text(encoding="utf-8")
        results.append((p, old, fn(old)))
    for p, old, new in results:
        if new != old:
            shutil.copy2(p, str(p) + ".bak")
            p.write_text(new, encoding="utf-8")
            print(f"patched {p.name}  (backup: {p.name}.bak)")
    print("\nDONE. Next: py build_dataset.py  ->  collect new classes  ->  py train_pro.py")


if __name__ == "__main__":
    main()
