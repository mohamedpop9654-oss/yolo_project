"""Smart Visual Assistant (v5) - built for a blind / visually impaired user.

Always on: money, potholes, vehicles, obstacles, people, traffic lights.
It speaks Egyptian Arabic, says WHERE things are (left / ahead / right) and how
close, warns about fast-approaching vehicles, and you can TALK to it.

Say (examples):
  "معايا كام في جيبي؟"   ضيف الفلوس دي / شيل دول / فضي الجيب   ده كام؟
  "وصفلي اللي حواليا"    -> AI description with directions  (needs ANTHROPIC_API_KEY)
  "اقرا"                  -> reads any text the camera sees    (needs ANTHROPIC_API_KEY)
  "أقدر أمشي؟"            -> checks the path ahead
  "الإشارة؟" "في عربيات؟" "مين قدامي؟" "فيه حفرة؟"
  "الساعة كام؟" "التاريخ؟" "كرر" "اسكت" "تقدر تعمل ايه؟"
  "يا مساعد ... (any question)"

  "ضيف 50 جنيه" / "صرفت 20 جنيه" / "الجيب بقى 500" / "ارجع آخر عملية" / "آخر العمليات"
  "صرفت كام النهارده؟" / "فكرني بعد 10 دقايق" / "الغي المنبه"

Keys: D describe | R read text | F flip camera | M mic | V voice | S shot | Q quit

Install:
  py -m pip install edge-tts sounddevice numpy opencv-python ultralytics
  py -m pip install SpeechRecognition anthropic   (optional)
Mic problems? run:  py mic_test.py
Tip: with headphones set ALLOW_INTERRUPT = True so you can say "اسكت" while it talks.
"""
import asyncio
import base64
import difflib
import hashlib
import json
import os
import queue
import re
import sys
import textwrap
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import app_settings
from app_settings import APP_DIR, DATA_DIR, FROZEN, SETTINGS_FILE

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    HAS_CUDA = False

BASE_DIR = APP_DIR

# Windowed .exe has no console: keep prints in a log file; make Arabic prints safe.
if sys.stdout is None:
    sys.stdout = open(DATA_DIR / "assistant.log", "a", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = sys.stdout
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ----------------------------- settings -----------------------------------
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "best.pt",
    BASE_DIR / "runs" / "detect" / "train_pro" / "weights" / "best.pt",
    BASE_DIR / "runs" / "detect" / "train_final" / "weights" / "best.pt",
    BASE_DIR / "runs" / "detect" / "train_merged-4" / "weights" / "best.pt",
]
COCO_MODEL = BASE_DIR / "models" / "yolov8s.pt"
if not COCO_MODEL.exists():
    COCO_MODEL = BASE_DIR / "yolov8s.pt"
WALLET_FILE = DATA_DIR / "wallet.json"

CAMERA_INDEX = 0
MIRROR_FIX = True                # un-mirror the picture (press F to toggle live)
ALLOW_INTERRUPT = False          # True = mic stays open while it speaks (use headphones)
MONEY_CONF = 0.60                # banknotes (live view)
COIN_CONF = 0.45                 # coins are harder, so a lower bar
POTHOLE_CONF = 0.55
COCO_CONF = 0.45
MAX_BOX_FRAC = 0.75
MIN_BOX_FRAC = 0.003
MIN_COIN_FRAC = 0.0006           # coins are small in the picture
WINDOW, NEED = 6, 3              # a detection must appear in NEED of the last WINDOW passes
IMGSZ = 640
CUSTOM_IMGSZ = 960 if HAS_CUDA else 768   # money model sees more detail (small coins)
DEEP_IMGSZ = 1280                          # on-demand accurate scan
DEEP_CONF_NOTE, DEEP_CONF_COIN = 0.50, 0.40
DEVICE = 0 if HAS_CUDA else "cpu"
VEHICLE_MIN_FRAC = 0.04
OBSTACLE_MIN_FRAC = 0.10

COCO_KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
             9: "traffic light", 10: "fire hydrant", 11: "stop sign", 13: "bench",
             15: "cat", 16: "dog", 56: "chair", 57: "couch", 58: "potted plant",
             59: "bed", 60: "dining table"}
VEHICLES = {"car", "truck", "bus", "motorcycle"}
OBSTACLES = {"bench", "chair", "couch", "potted plant", "bed", "dining table",
             "fire hydrant", "bicycle", "dog"}

VOICE = "ar-EG-SalmaNeural"      # or "ar-EG-ShakirNeural" (male)
VOICE_RATE = "+8%"
MIC_MIN_THRESHOLD = 250.0        # raise it if the mic picks up too much noise
MIC_DEVICE = None                # None = Windows default mic, or a device number from mic_test.py
GOOGLE_STT_KEY = "AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw"  # public key used by SpeechRecognition
CLAUDE_MODEL = "claude-sonnet-5-5"

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {"money": (0, 215, 255), "pothole": (0, 0, 255), "coco": (255, 140, 0)}

# ----------------------- Egyptian Arabic phrases --------------------------
MONEY_AR = {
    "half_pound_coin": "نص جنيه", "0.5_coin": "نص جنيه",
    "1_pound_note": "جنيه ورق", "1_note": "جنيه ورق",
    "1_pound_coin": "جنيه معدن", "1_coin": "جنيه معدن",
    "5_pound": "خمسة جنيه", "5": "خمسة جنيه",
    "10_pound": "عشرة جنيه", "10_pound_new": "عشرة جنيه", "10": "عشرة جنيه", "10_new": "عشرة جنيه",
    "20_pound": "عشرين جنيه", "20_pound_new": "عشرين جنيه", "20": "عشرين جنيه", "20_new": "عشرين جنيه",
    "50_pound": "خمسين جنيه", "50": "خمسين جنيه",
    "100_pound": "ميت جنيه", "100": "ميت جنيه",
    "200_pound": "ميتين جنيه", "200": "ميتين جنيه",
}
AR_NAMES = {"person": "شخص", "bicycle": "عجلة", "car": "عربية", "motorcycle": "موتوسيكل",
            "bus": "أتوبيس", "truck": "عربية نقل", "traffic light": "إشارة مرور",
            "fire hydrant": "حنفية حريق", "stop sign": "علامة قف", "bench": "دكة",
            "cat": "قطة", "dog": "كلب", "chair": "كرسي", "couch": "كنبة",
            "potted plant": "نبتة", "bed": "سرير", "dining table": "ترابيزة"}
SIDE_PHRASE = {"left": "على شمالك", "right": "على يمينك", "center": "قدامك"}

READY_PHRASE = "المساعد جاهز"
NOTHING_PHRASE = "مش شايف حاجة مهمة قدامك"
UNKNOWN_PHRASE = "معلش مفهمتش، ممكن تعيد تاني؟"
NO_POTHOLE_PHRASE = "مفيش حفر قدامك"
NO_VEHICLE_PHRASE = "مفيش عربيات قدامك"
NO_PEOPLE_PHRASE = "مفيش حد قدامك"
NO_LIGHT_PHRASE = "مش شايف إشارة مرور قدامك"
EMPTY_WALLET_PHRASE = "الجيب فاضي"
CLEARED_PHRASE = "فضيت الجيب"
NO_MONEY_PHRASE = "مش شايف فلوس قدام الكاميرا"
DARK_PHRASE = "الكاميرا مضلمة أو متغطية"
CAMERA_FAIL_PHRASE = "الكاميرا مش شغالة"
CLEAR_PATH_PHRASE = "مش شايف عوائق قدامك دلوقتي، بس اتأكد بنفسك"
NEED_KEY_PHRASE = "محتاج مفتاح ANTHROPIC_API_KEY عشان أجاوب على ده"
HELP_PHRASE = ("أقدر أعد الفلوس وأضيف وأصرف من الجيب، وأفكرك بالمواعيد، وأقولك مين قدامك، وأحذرك من الحفر والعربيات والعوائق، "
               "وأقرا الإشارة، وأقولك الساعة والتاريخ، وأقرا اللي مكتوب. "
               "جرب قول: وصفلي اللي حواليا، أو اقرا، أو أقدر أمشي.")

ONES = {1: "واحد", 2: "اتنين", 3: "تلاتة", 4: "أربعة", 5: "خمسة", 6: "ستة", 7: "سبعة",
        8: "تمانية", 9: "تسعة", 10: "عشرة", 11: "إحداشر", 12: "اتناشر", 13: "تلاتاشر",
        14: "أربعتاشر", 15: "خمستاشر", 16: "ستاشر", 17: "سبعتاشر", 18: "تمنتاشر",
        19: "تسعتاشر"}
TENS = {2: "عشرين", 3: "تلاتين", 4: "أربعين", 5: "خمسين", 6: "ستين", 7: "سبعين",
        8: "تمانين", 9: "تسعين"}
HUNDREDS = {1: "ميت", 2: "ميتين", 3: "تلتمية", 4: "ربعمية", 5: "خمسمية", 6: "ستمية",
            7: "سبعمية", 8: "تمنمية", 9: "تسعمية"}
WEEKDAYS = ["الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "السبت", "الحد"]
MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
          "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def num_to_ar(n):
    """Integer -> Egyptian Arabic words (up to 99,999; digits beyond that)."""
    if n == 0:
        return "صفر"
    if n >= 100000:
        return str(n)
    parts = []
    th, rem = divmod(n, 1000)
    if th:
        if th == 1:
            parts.append("ألف")
        elif th == 2:
            parts.append("ألفين")
        elif th <= 10:
            parts.append(f"{ONES[th]} آلاف")
        else:
            parts.append(f"{num_to_ar(th)} ألف")
    h, rem = divmod(rem, 100)
    if h:
        parts.append(HUNDREDS[h])
    if rem:
        if rem < 20:
            parts.append(ONES[rem])
        else:
            t, o = divmod(rem, 10)
            parts.append((f"{ONES[o]} و" if o else "") + TENS[t])
    return " و".join(parts)


def total_phrase(total):
    whole = int(total)
    half = (total - whole) >= 0.5
    if half:
        if whole == 0:
            return "نص جنيه"
        if whole == 1:
            return "جنيه ونص"
        return f"{num_to_ar(whole)} جنيه ونص"
    if whole == 1:
        return "جنيه واحد"
    if whole == 2:
        return "جنيهين"
    return f"{num_to_ar(whole)} جنيه"


def money_phrase(name):
    return MONEY_AR.get(name, f"{name} جنيه")


def money_value(name):
    """'half_pound_coin' -> 0.5 ; '10_pound_new' -> 10 ; 'pothole' -> None"""
    if name.startswith("half"):
        return 0.5
    try:
        return float(name.split("_")[0])
    except ValueError:
        return None


def items_total(items):
    return sum((money_value(n) or 0) * c for n, c in items.items())


def items_phrases(items):
    out = []
    for name, count in sorted(items.items()):
        p = money_phrase(name)
        if count == 1:
            out.append(p)
            continue
        coin = "coin" in name or name.startswith("half")
        two, few, many = (("عملتين", "عملات", "عملة") if coin
                          else ("ورقتين", "ورقات", "ورقة"))
        if count == 2:
            out.append(f"{two} {p}")
        elif count <= 10:
            out.append(f"{num_to_ar(count)} {few} {p}")
        else:
            out.append(f"{num_to_ar(count)} {many} {p}")
    return out


def money_announcement(items):
    phrases = items_phrases(items)
    if sum(items.values()) == 1:
        return f"ده {phrases[0]}"
    return f"معاك {' و'.join(phrases)}، والمجموع {total_phrase(items_total(items))}"


def wallet_announcement(items):
    total = items_total(items)
    if total <= 0:
        return EMPTY_WALLET_PHRASE
    phrases = items_phrases(items)
    if sum(items.values()) == 1:
        return f"معاك {phrases[0]} في الجيب"
    return f"معاك {' و'.join(phrases)} في الجيب، والمجموع {total_phrase(total)}"


def people_phrase(n, side=None):
    sp = SIDE_PHRASE[side] if side else "قدامك"
    if n == 1:
        return f"فيه شخص {sp}"
    if n == 2:
        return f"فيه شخصين {sp}"
    if 3 <= n <= 10:
        return f"فيه {ONES[n]} أشخاص {sp}"
    return f"فيه {n} شخص {sp}"


def people_summary(people):
    if not people:
        return NO_PEOPLE_PHRASE
    by_side = defaultdict(int)
    for _, side, _ in people:
        by_side[side] += 1
    return "، ".join(people_phrase(n, s) for s, n in by_side.items())


def dist_word(frac):
    return "قريب جداً" if frac >= 0.25 else "قريب" if frac >= 0.08 else ""


def object_phrase(name, frac, side):
    return f"فيه {AR_NAMES.get(name, name)} {SIDE_PHRASE[side]} {dist_word(frac)}".strip()


def light_phrase(color):
    return {"red": "الإشارة حمرا، قف",
            "yellow": "الإشارة صفرا، استنى",
            "green": "الإشارة خضرا، ممكن تعدي بحذر وتتأكد من العربيات"}.get(color, NO_LIGHT_PHRASE)


def vehicles_phrase(w):
    if not w["vehicles"]:
        return NO_VEHICLE_PHRASE
    items = sorted(w["vehicles"], key=lambda v: -v[1])[:3]
    return "، ".join(object_phrase(n, f, s) for n, f, s, _ in items)


def path_phrase(w):
    threats = []
    for f, s, _ in w["potholes"]:
        if s == "center":
            threats.append("فيه حفرة قدامك")
    for name, f, s, _ in w["vehicles"]:
        if s == "center" or f >= 0.08:
            threats.append(object_phrase(name, f, s))
    for name, f, s, _ in w["obstacles"]:
        if s == "center":
            threats.append(object_phrase(name, f, s))
    for f, s, _ in w["people"]:
        if s == "center" and f >= 0.05:
            threats.append("فيه شخص قدامك")
    return "خد بالك، " + "، ".join(threats[:3]) if threats else CLEAR_PATH_PHRASE


def describe_world(w):
    parts = []
    for f, s, _ in sorted(w["potholes"], reverse=True)[:2]:
        parts.append(f"فيه حفرة {SIDE_PHRASE[s]}")
    for name, f, s, _ in sorted(w["vehicles"], key=lambda v: -v[1])[:3]:
        parts.append(object_phrase(name, f, s))
    for name, f, s, _ in sorted(w["obstacles"], key=lambda v: -v[1])[:3]:
        parts.append(object_phrase(name, f, s))
    if w["people"]:
        parts.append(people_summary(w["people"]))
    if w["light"]:
        parts.append(light_phrase(w["light"]))
    if w["money"]:
        parts.append(money_announcement(w["money"]))
    return "، ".join(parts) if parts else NOTHING_PHRASE


def time_phrase(now):
    h, m = now.hour % 12 or 12, now.minute
    nh = (now.hour + 1) % 12 or 12
    if m == 0:
        return f"الساعة {ONES[h]} بالظبط"
    if m == 15:
        return f"الساعة {ONES[h]} وربع"
    if m == 30:
        return f"الساعة {ONES[h]} ونص"
    if m == 45:
        return f"الساعة {ONES[nh]} إلا ربع"
    mins = "ودقيقة" if m == 1 else "ودقيقتين" if m == 2 else f"و{num_to_ar(m)} دقيقة"
    return f"الساعة {ONES[h]} {mins}"


def date_phrase(now):
    return f"النهارده {WEEKDAYS[now.weekday()]} {num_to_ar(now.day)} {MONTHS[now.month - 1]}"


def english_context(w, wallet_total):
    side = {"left": "left", "right": "right", "center": "ahead"}

    def dist(f):
        return "very close" if f >= 0.25 else "close" if f >= 0.08 else "far"

    parts = []
    if w["people"]:
        parts.append("people: " + ", ".join(f"{side[s]} ({dist(f)})" for f, s, _ in w["people"]))
    if w["potholes"]:
        parts.append("potholes: " + ", ".join(f"{side[s]} ({dist(f)})" for f, s, _ in w["potholes"]))
    if w["vehicles"]:
        parts.append("vehicles: " + ", ".join(f"{n} {side[s]} ({dist(f)})" for n, f, s, _ in w["vehicles"]))
    if w["obstacles"]:
        parts.append("obstacles: " + ", ".join(f"{n} {side[s]} ({dist(f)})" for n, f, s, _ in w["obstacles"]))
    if w["light"]:
        parts.append(f"traffic light: {w['light']}")
    if w["money"]:
        parts.append(f"money in view: {w['money']}")
    parts.append(f"pocket total: {wallet_total:g} EGP")
    return "; ".join(parts)


# ----------------------- amounts, durations -------------------------------
_NUM = {}
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _num_words():
    if not _NUM:
        for k, v in ONES.items():
            _NUM[norm(v)] = k
        for k, v in TENS.items():
            _NUM[norm(v)] = k * 10
        for k, v in HUNDREDS.items():
            _NUM[norm(v)] = k * 100
        extra = {"ميه": 100, "مايه": 100, "ميتن": 200, "اثنين": 2, "ثلاثه": 3, "تلات": 3,
                 "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "تمن": 8, "تسع": 9, "عشر": 10,
                 "ثمانيه": 8, "واحده": 1, "نص": 0.5, "ربع": 0.25, "تلتميه": 300, "تلتمايه": 300}
        _NUM.update({norm(k): v for k, v in extra.items()})
    return _NUM


def parse_amount(text):
    """Digits or Egyptian number words -> float ('خمسين' -> 50, 'ميت وخمسين' -> 150), else None."""
    t = norm(text).translate(_ARABIC_DIGITS)
    m = re.search(r"\d+(?:[.,]\d+)?", t)
    if m:
        return float(m.group().replace(",", ".")) or None
    nums = _num_words()
    thousands = ("الف", "الاف")
    total = cur = 0.0
    found = False
    for tok in t.split():
        w = tok[1:] if tok.startswith("و") and (tok[1:] in nums or tok[1:] in thousands
                                                 or tok[1:] == "الفين") else tok
        if w in thousands:
            total += (cur or 1) * 1000
            cur, found = 0.0, True
        elif w == "الفين":
            total += 2000
            found = True
        elif w in nums:
            cur += nums[w]
            found = True
    value = total + cur
    return value if found and value > 0 else None


def parse_duration(text):
    """'بعد عشر دقايق' -> 600 seconds, 'نص ساعة' -> 1800, or None."""
    t = norm(text)
    amount = parse_amount(text)
    if amount is None:
        amount = 2 if ("ساعتين" in t or "دقيقتين" in t) else 1 if ("ساع" in t or "دقيق" in t) else None
    if amount is None:
        return None
    if "ساع" in t:
        return int(amount * 3600)
    if "ثاني" in t or "ثواني" in t:
        return int(amount)
    return int(amount * 60)


def dur_phrase(sec):
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append("ساعة" if h == 1 else "ساعتين" if h == 2 else f"{num_to_ar(h)} ساعات")
    if m:
        parts.append("دقيقة" if m == 1 else "دقيقتين" if m == 2 else
                     f"{num_to_ar(m)} دقايق" if m <= 10 else f"{num_to_ar(m)} دقيقة")
    if s:
        parts.append("ثانية" if s == 1 else "ثانيتين" if s == 2 else
                     f"{num_to_ar(s)} ثواني" if s <= 10 else f"{num_to_ar(s)} ثانية")
    return " و".join(parts) or "لحظة"


# ----------------------- understanding Egyptian Arabic --------------------
def norm(text):
    t = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        t = t.replace(a, b)
    return re.sub(r"[^\w\s]", " ", t.lower()).strip()


def _variants(t):
    out = []
    for tok in t.split():
        out.append(tok)
        if tok.startswith("ال") and len(tok) > 3:
            out.append(tok[2:])
        if tok[:1] in "وبف" and len(tok) > 3:
            out.append(tok[1:])
    return out


def _match(tok, stem):
    """Prefix match, plus a fuzzy match so small speech-recognition mistakes still work."""
    if tok.startswith(stem):
        return True
    if len(stem) >= 4 and len(tok) >= 4:
        return difflib.SequenceMatcher(None, tok[:len(stem)], stem).ratio() >= 0.85
    return False


def interpret(text):
    """Egyptian Arabic sentence -> intent name (or None)."""
    t = norm(text)
    v = _variants(t)

    def has(*stems):
        stems = [norm(s) for s in stems]
        return any(_match(x, s) for x in v for s in stems)

    def exact(*words):
        words = [norm(w) for w in words]
        return any(x in words for x in v)

    if has("فكرني", "ذكرني", "منبه", "عداد", "نبهني"):
        return "timer_cancel" if has("الغي", "وقف", "امسح") else "timer"
    if exact("اسكت", "كفايه", "وقف", "بس", "اهدا") or has("اسكت"):
        return "stop"
    if has("كرر") or exact("اعد", "تاني"):
        return "repeat"
    if has("ساعه") or (has("وقت") and exact("كام", "كم")):
        return "time"
    if has("تاريخ", "نهارده") and not has("صرفت", "صرف", "مصروف", "مصاريف"):
        return "date"
    if has("اشار"):
        return "light"
    if has("عربي", "عربيات", "سيار"):
        return "vehicles"
    if has("امشي", "اتحرك", "سالك", "طريق", "امان"):
        return "path"
    if has("اقرا", "اقري", "مكتوب"):
        return "read"
    if has("فضي", "امسح", "صفر", "فاضي") and has("جيب", "محفظ"):
        return "wallet_clear"
    if has("اضبط", "ظبط", "خلي", "بقي") and has("جيب", "محفظ"):
        return "wallet_set"
    if has("ارجع", "تراجع", "الغي"):
        return "wallet_undo"
    if has("عمليات", "حركات", "كشف"):
        return "wallet_history"
    if has("مصروف", "مصاريف") or (has("صرفت", "صرف") and exact("كام", "كم")):
        return "spent"
    if has("جيب", "محفظ", "معايا", "معاي", "معي", "بقالي", "عندي", "فلوسي") and \
            exact("كام", "كم", "اجمالي", "مجموع", "كميه", "قد"):
        return "wallet_query"
    if has("ضيف", "اضيف", "زود", "حط", "اضاف", "سجل", "خزن"):
        return "wallet_add"
    if has("شيل", "اشيل", "صرف", "دفعت", "نقص", "اخصم", "طلع", "ادفع"):
        return "wallet_remove"
    if has("حفر"):
        return "pothole"
    if has("شخص", "اشخاص", "ناس") or exact("مين", "حد"):
        return "people"
    if has("وصف", "اوصف", "حوالي", "حولي") or \
            (exact("ايه", "اي") and has("قدام")):
        return "describe"
    if exact("كام", "بكام") and has("ده", "دي", "دول", "قدام", "هنا", "فلوس"):
        return "look_money"
    if has("تعمل ايه", "تقدر", "ساعد", "نجده") or (exact("تعمل") and exact("ايه")):
        return "help"
    if has("مساعد", "كلود"):
        return "ask_ai"
    return None


# ----------------------------- pocket (wallet) ----------------------------
DENOMS = [(200, "200_pound"), (100, "100_pound"), (50, "50_pound"), (20, "20_pound"),
          (10, "10_pound"), (5, "5_pound"), (1, "1_pound_coin"), (0.5, "half_pound_coin")]


def break_amount(amount):
    """50.5 -> {'50_pound': 1, 'half_pound_coin': 1} (fewest notes/coins)."""
    left, out = round(amount * 2) / 2, {}
    for value, name in DENOMS:
        n = int(left // value)
        if n:
            out[name] = n
            left -= n * value
    return out


class Wallet:
    """The pocket: notes by type + a history so any operation can be undone."""

    def __init__(self):
        self.items, self.history = {}, []
        try:
            if WALLET_FILE.exists():
                data = json.loads(WALLET_FILE.read_text(encoding="utf-8"))
                raw = data["items"] if isinstance(data.get("items"), dict) else data
                self.items = {k: int(v) for k, v in raw.items() if int(v) > 0}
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
        before = dict(self.items)
        for n, c in items.items():
            self.items[n] = self.items.get(n, 0) + c
        self._log("add", items_total(items), before)
        self._save()

    def add_amount(self, amount):
        self.add(break_amount(amount))

    def remove(self, items):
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
        """Spend `amount` using the notes you hold (gets change back). None if not enough."""
        need = int(round(amount * 2))
        notes = []
        for name, count in self.items.items():
            v = money_value(name)
            if v:
                notes += [(name, int(v * 2))] * count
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
        change = break_amount((best - need) / 2) if best > need else {}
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
        self.items = dict(self.history.pop()["before"])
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
                out.append(f"ضفت {total_phrase(h['amount'])}")
            elif h["op"] == "remove":
                out.append(f"صرفت {total_phrase(h['amount'])}")
            else:
                out.append("فضيت الجيب")
        return out


# ----------------------------- voice output -------------------------------
class Speaker:
    """Egyptian Arabic TTS (edge-tts) with an on-disk cache. Windows playback via MCI."""

    def __init__(self):
        self.q = queue.Queue()
        self.enabled = True
        self.playing = False
        self.last_end = 0.0
        self.last_text = ""
        self.cache = DATA_DIR / "tts_cache"
        self.cache.mkdir(exist_ok=True)
        self.warned = False
        threading.Thread(target=self._run, daemon=True).start()

    def busy(self):
        return self.playing or not self.q.empty()

    def _path(self, text):
        key = (VOICE + VOICE_RATE + text).encode("utf-8")
        return self.cache / (hashlib.md5(key).hexdigest() + ".mp3")

    def ensure(self, text):
        path = self._path(text)
        if path.exists() and path.stat().st_size > 0:
            return path
        try:
            import edge_tts
            asyncio.run(edge_tts.Communicate(text, VOICE, rate=VOICE_RATE).save(str(path)))
            return path if path.exists() else None
        except Exception as e:
            if not self.warned:
                print(f"[VOICE] cannot generate speech ({e}). "
                      "Run: py -m pip install edge-tts  (and check internet)")
                self.warned = True
            return None

    def stop(self):
        """Stop talking right now and drop everything queued."""
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if sys.platform.startswith("win"):
            import ctypes
            ctypes.windll.winmm.mciSendStringW("stop tts", None, 0, None)

    def prewarm(self, phrases):
        threading.Thread(target=lambda: [self.ensure(p) for p in phrases],
                         daemon=True).start()

    def say(self, text, urgent=False):
        if not self.enabled or not text:
            return
        if urgent:
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
        if self.q.qsize() < 3:
            self.q.put(text)

    def _run(self):
        while True:
            text = self.q.get()
            self.playing = True
            self.last_text = text
            try:
                path = self.ensure(text)
                if path is not None:
                    self._play(path)
            finally:
                self.playing = False
                self.last_end = time.time()

    @staticmethod
    def _play(path):
        if not sys.platform.startswith("win"):
            print(f"[VOICE] {path}")
            return
        import ctypes
        mci = ctypes.windll.winmm.mciSendStringW
        mci("close tts", None, 0, None)
        mci(f'open "{path}" type mpegvideo alias tts', None, 0, None)
        mci("play tts wait", None, 0, None)
        mci("close tts", None, 0, None)


# ----------------------------- voice input --------------------------------
def google_stt_all(raw16k):
    """16 kHz 16-bit mono PCM bytes -> list of Arabic (Egypt) transcripts, best first."""
    try:
        import speech_recognition as sr
    except Exception:
        sr = None
    if sr is not None:
        try:
            res = sr.Recognizer().recognize_google(
                sr.AudioData(raw16k, 16000, 2), language="ar-EG", show_all=True)
        except sr.UnknownValueError:
            return []
        alts = res.get("alternative", []) if isinstance(res, dict) else []
        return [a["transcript"] for a in alts if a.get("transcript")]
    # fallback without the SpeechRecognition package
    import urllib.request
    url = ("http://www.google.com/speech-api/v2/recognize?output=json&lang=ar-EG"
           "&maxresults=5&key=" + GOOGLE_STT_KEY)
    req = urllib.request.Request(url, data=raw16k,
                                 headers={"Content-Type": "audio/l16; rate=16000"})
    body = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "ignore")
    out = []
    for line in body.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        for res in data.get("result", []):
            out += [a["transcript"] for a in res.get("alternative", []) if a.get("transcript")]
        if out:
            return out
    return out


def google_stt(raw16k):
    """Best single transcript (used by mic_test.py), or None."""
    alts = google_stt_all(raw16k)
    return alts[0] if alts else None


class Listener:
    """Always-listening microphone: detects speech, sends it to Google STT (ar-EG)."""

    RATE = 16000

    def __init__(self, out_q, is_muted):
        self.out_q = out_q
        self.is_muted = is_muted
        self.enabled = True
        self.ok = False
        self.level = 0.0
        self.threshold = MIC_MIN_THRESHOLD
        self.warned = False
        try:
            import numpy  # noqa: F401
            import sounddevice  # noqa: F401
            self.ok = True
        except Exception as e:
            print(f"[MIC] disabled ({e}). Run: py -m pip install sounddevice numpy")
        if self.ok:
            threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _open(sd):
        last = None
        for want in (16000, None):
            try:
                info = sd.query_devices(MIC_DEVICE, "input")
                rate = want or int(info["default_samplerate"])
                stream = sd.InputStream(device=MIC_DEVICE, samplerate=rate, channels=1,
                                        dtype="int16", blocksize=int(rate * 0.05))
                stream.start()
                print(f"[MIC] using: {info['name']} @ {rate} Hz")
                return stream, rate
            except Exception as e:
                last = e
        raise last

    def _run(self):
        import numpy as np
        import sounddevice as sd

        try:
            stream, rate = self._open(sd)
        except Exception as e:
            print(f"[MIC] cannot open microphone: {e}\n"
                  "      Check Windows Settings > Privacy > Microphone, then run: py mic_test.py")
            self.ok = False
            return

        block = int(rate * 0.05)                 # 50 ms blocks
        PRE, END_SILENCE, MAX_BLOCKS = 8, 11, 200  # 0.4 s pre-roll, 0.55 s end silence, 10 s max

        def rms(a):
            return float(np.sqrt(np.mean(a.astype(np.float32) ** 2)))

        noise = float(np.mean([rms(stream.read(block)[0]) for _ in range(20)]))
        self.threshold = max(MIC_MIN_THRESHOLD, noise * 2.5)
        print(f"[MIC] listening (threshold {self.threshold:.0f})")

        pre, frames, started, silent, loud = deque(maxlen=PRE), [], False, 0, 0
        while True:
            try:
                data, _ = stream.read(block)
            except Exception as e:
                print(f"[MIC] read error: {e}")
                time.sleep(0.5)
                continue
            self.level = rms(data)
            if not self.enabled or self.is_muted():
                pre.clear()
                frames, started, silent, loud = [], False, 0, 0
                continue
            if self.level > self.threshold:
                silent = 0
                if started:
                    frames.append(data)
                else:
                    pre.append(data)
                    loud += 1
                    if loud >= 2:            # 100 ms of sound = speech (ignores clicks)
                        frames, started = list(pre), True
            else:
                loud = 0
                if started:
                    frames.append(data)
                    silent += 1
                    if silent >= END_SILENCE:
                        self._dispatch(frames, rate, np)
                        frames, started, silent = [], False, 0
                else:
                    pre.append(data)
                    noise = 0.95 * noise + 0.05 * self.level   # follow background noise
                    self.threshold = max(MIC_MIN_THRESHOLD, noise * 2.5)
            if started and len(frames) > MAX_BLOCKS:
                self._dispatch(frames, rate, np)
                frames, started, silent = [], False, 0

    def _dispatch(self, frames, rate, np):
        audio = np.concatenate(frames).astype(np.float32).reshape(-1)
        if len(audio) / rate < 0.4:
            return
        if rate != self.RATE:
            n = int(len(audio) * self.RATE / rate)
            audio = np.interp(np.linspace(0, len(audio) - 1, n),
                              np.arange(len(audio)), audio)
        audio = audio - float(np.mean(audio))          # remove DC offset
        peak = float(np.max(np.abs(audio)))
        if peak < 1:
            return
        audio = np.clip(audio * min(8.0, 20000.0 / peak), -32768, 32767)  # normalize volume
        raw = audio.astype(np.int16).tobytes()
        threading.Thread(target=self._recognize, args=(raw,), daemon=True).start()

    def _recognize(self, raw):
        try:
            alts = google_stt_all(raw)
        except Exception as e:
            if not self.warned:
                print(f"[MIC] speech recognition failed ({e}). Check internet.")
                self.warned = True
            return
        if alts:
            print(f"[HEARD] {alts[0]}")
            self.out_q.put(alts)


# ----------------------------- AI brain (optional) ------------------------
class Brain:
    """Claude: describes the scene / reads text / answers questions. Runs in a thread."""

    def __init__(self, speaker):
        self.speaker = speaker
        self.text = ""
        self.stamp = 0.0
        self.busy = False

    @staticmethod
    def available():
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except Exception:
            return False

    def _set(self, text):
        self.text, self.stamp = text, time.time()

    def request(self, question, state, frame, task="ask"):
        if self.busy:
            return
        if not self.available():
            self._set("Set ANTHROPIC_API_KEY (and pip install anthropic) for AI answers")
            self.speaker.say(NEED_KEY_PHRASE, urgent=True)
            return
        scale = 1280 / frame.shape[1] if task == "read" else 960 / frame.shape[1]
        ok, buf = cv2.imencode(".jpg", cv2.resize(frame, None, fx=scale, fy=scale),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return
        self.busy = True
        self._set("Thinking...")
        self.speaker.say("ثانية واحدة", urgent=True)
        threading.Thread(target=self._worker,
                         args=(question, state, base64.b64encode(buf).decode(), task),
                         daemon=True).start()

    def _worker(self, question, state, b64, task):
        try:
            import anthropic
            if task == "describe":
                instruction = ("Describe the scene for a blind person in 2-3 short sentences: "
                               "hazards first, always say left / right / ahead and rough distance, "
                               "then notable objects, people, and any readable sign.")
            elif task == "read":
                instruction = ("Read aloud ALL readable text in the image (signs, labels, medicine "
                               "boxes, documents, banknote values). If nothing is readable say so. "
                               "Keep it under 4 sentences.")
            else:
                instruction = (f"User said: {question}\n"
                               "Answer in ONE or TWO short sentences, useful and friendly.")
            prompt = (
                "You are the voice of a smart assistant for a blind Egyptian user wearing a camera. "
                f"Detector info: {state.get('context', '')}\n{instruction}\n"
                "Reply with exactly two parts separated by '|||': first the answer in "
                "English, then the same answer in natural Egyptian Arabic (colloquial "
                "Egyptian dialect, no diacritics).")
            resp = anthropic.Anthropic().messages.create(
                model=CLAUDE_MODEL, max_tokens=450 if task == "read" else 300,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64",
                                                 "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": prompt}]}])
            en, _, ar = resp.content[0].text.strip().partition("|||")
            self._set(en.strip())
            self.speaker.say((ar or en).strip(), urgent=True)
        except Exception as e:
            self._set(f"AI error: {str(e)[:80]}")
        finally:
            self.busy = False


# ----------------------------- helpers ------------------------------------
def put_text(img, text, pos, color=(255, 255, 255), scale=0.65, thick=2):
    cv2.putText(img, text, pos, FONT, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, text, pos, FONT, scale, color, thick)


def draw_box(img, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 2)
    cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
    cv2.putText(img, label, (x1 + 3, y1 - 5), FONT, 0.55, (0, 0, 0), 2)


class Stabilizer:
    """Keeps a detection only if it is seen consistently over several passes."""

    def __init__(self):
        self.hist = defaultdict(lambda: deque(maxlen=WINDOW))
        self.last = {}

    def update(self, dets):
        for name in set(self.hist) | set(dets):
            self.hist[name].append(len(dets.get(name, [])))
            if name in dets:
                self.last[name] = dets[name]
        confirmed = {}
        for name, h in self.hist.items():
            if sum(1 for c in h if c > 0) >= NEED and name in self.last:
                count = max(1, sorted(h)[len(h) // 2])
                confirmed[name] = self.last[name][:count]
        return confirmed


# ----------------------------- detection ----------------------------------
def load_custom_model():
    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit("No trained model found. Train first (train.py / train_daily.py).")
    print(f"[MODEL] {path}")
    return YOLO(str(path))


MODEL_LOCK = threading.Lock()      # the money model is used by two threads


def infer_kwargs(imgsz=None):
    kw = dict(imgsz=imgsz or IMGSZ, device=DEVICE, verbose=False)
    if HAS_CUDA:
        kw["half"] = True
    return kw


def is_coin(name):
    return "coin" in name


def detect_custom(model, frame):
    h, w = frame.shape[:2]
    frame_area = h * w
    with MODEL_LOCK:
        res = model(frame, conf=0.25, iou=0.5, agnostic_nms=True, max_det=15,
                    **infer_kwargs(CUSTOM_IMGSZ))[0]
    dets = defaultdict(list)
    for b in res.boxes:
        name = model.names[int(b.cls[0])]
        conf = float(b.conf[0])
        need = POTHOLE_CONF if name == "pothole" else COIN_CONF if is_coin(name) else MONEY_CONF
        if conf < need:
            continue
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        frac = (x2 - x1) * (y2 - y1) / frame_area
        if frac > MAX_BOX_FRAC or frac < (MIN_COIN_FRAC if is_coin(name) else MIN_BOX_FRAC):
            continue
        dets[name].append((conf, (x1, y1, x2, y2)))
    for v in dets.values():
        v.sort(reverse=True)
    return dets


def deep_scan(model, frame):
    """Slow but accurate money count for ONE frame: big input + test-time augmentation."""
    with MODEL_LOCK:
        res = model(frame, conf=0.30, iou=0.5, agnostic_nms=True, max_det=30,
                    augment=True, **infer_kwargs(DEEP_IMGSZ))[0]
    items = defaultdict(int)
    for b in res.boxes:
        name = model.names[int(b.cls[0])]
        if name == "pothole" or money_value(name) is None:
            continue
        if float(b.conf[0]) >= (DEEP_CONF_COIN if is_coin(name) else DEEP_CONF_NOTE):
            items[name] += 1
    return dict(items)


def detect_coco(model, frame):
    res = model(frame, conf=COCO_CONF, iou=0.5, classes=list(COCO_KEEP),
                max_det=20, **infer_kwargs())[0]
    dets = defaultdict(list)
    for b in res.boxes:
        name = COCO_KEEP[int(b.cls[0])]
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        dets[name].append((float(b.conf[0]), (x1, y1, x2, y2)))
    for v in dets.values():
        v.sort(reverse=True)
    return dets


def side_of(box, width):
    cx = (box[0] + box[2]) / 2 / width
    return "left" if cx < 0.35 else "right" if cx > 0.65 else "center"


def light_color(frame, box):
    """'red' / 'yellow' / 'green' from the pixels inside a traffic-light box, or None."""
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 3:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 100, 150), (10, 255, 255)) | \
        cv2.inRange(hsv, (170, 100, 150), (180, 255, 255))
    counts = {"red": cv2.countNonZero(red),
              "yellow": cv2.countNonZero(cv2.inRange(hsv, (15, 100, 150), (35, 255, 255))),
              "green": cv2.countNonZero(cv2.inRange(hsv, (40, 60, 150), (90, 255, 255)))}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 6 else None


def empty_world():
    return dict(seq=0, money={}, potholes=[], people=[], vehicles=[], obstacles=[],
                light=None, dark=False, draw=[])


def build_world(custom_d, coco_d, frame, seq):
    """Turns raw detections into a scene: what, where (left/ahead/right) and how big (close)."""
    h, w = frame.shape[:2]
    area = float(h * w)
    world = empty_world()
    world["seq"] = seq

    def info(box):
        return (box[2] - box[0]) * (box[3] - box[1]) / area, side_of(box, w)

    for name, items in custom_d.items():
        is_money = name != "pothole" and money_value(name) is not None
        if is_money:
            world["money"][name] = len(items)
        for conf, box in items:
            if name == "pothole":
                f, s = info(box)
                world["potholes"].append((f, s, box))
                world["draw"].append((f"{name} {conf:.2f}", box, "pothole"))
            elif is_money:
                world["draw"].append((f"{name} {conf:.2f}", box, "money"))

    for name, items in coco_d.items():
        for conf, box in items:
            f, s = info(box)
            world["draw"].append((f"{name} {conf:.2f}", box, "coco"))
            if name == "person":
                world["people"].append((f, s, box))
            elif name in VEHICLES:
                world["vehicles"].append((name, f, s, box))
            elif name in OBSTACLES and f >= OBSTACLE_MIN_FRAC:
                world["obstacles"].append((name, f, s, box))
            elif name == "traffic light" and world["light"] is None:
                world["light"] = light_color(frame, box)

    world["dark"] = float(cv2.resize(frame, (64, 36)).mean()) < 25
    return world


# ----------------------------- camera + vision threads --------------------
class Camera(threading.Thread):
    """Reads the camera in its own thread, always keeping only the NEWEST frame (no lag)."""

    def __init__(self):
        super().__init__(daemon=True)
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if not self.cap.isOpened():
            sys.exit("Error: Camera could not open")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self.mirror = MIRROR_FIX
        self.frame, self.n = None, 0
        self.lock = threading.Lock()
        self.running, self.failed = True, False

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.failed = True
                break
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self.lock:
                self.frame, self.n = frame, self.n + 1

    def read(self):
        with self.lock:
            return self.frame, self.n

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


class Vision(threading.Thread):
    """Runs both YOLO models on the newest frame in the background, so the video never freezes."""

    def __init__(self, camera, custom, coco):
        super().__init__(daemon=True)
        self.camera, self.custom, self.coco = camera, custom, coco
        self.money_stab, self.coco_stab = Stabilizer(), Stabilizer()
        self.world = empty_world()
        self.fps = 0.0
        self.running = True
        self.seq = 0

    def run(self):
        last_n, t_prev = -1, time.time()
        while self.running:
            frame, n = self.camera.read()
            if frame is None or n == last_n:
                time.sleep(0.005)
                continue
            last_n = n
            try:
                custom_d = self.money_stab.update(detect_custom(self.custom, frame))
                coco_d = self.coco_stab.update(detect_coco(self.coco, frame))
                self.seq += 1
                self.world = build_world(custom_d, coco_d, frame, self.seq)
            except Exception as e:
                print(f"[VISION] error: {e}")
                time.sleep(0.5)
            now = time.time()
            self.fps = 0.8 * self.fps + 0.2 / max(now - t_prev, 1e-3)
            t_prev = now


# ----------------------------- automatic voice alerts ---------------------
class Alerts:
    """Decides what to say on its own: hazards first, then people, lights, money."""

    def __init__(self, speaker):
        self.sp = speaker
        self.last = {}
        self.veh_hist = deque()
        self.last_seq = -1
        self.light_prev, self.light_since, self.light_said = None, time.time(), None
        self.sig, self.sig_since, self.spoken_sig = (), time.time(), ()
        self.people_n, self.people_since, self.people_said = 0, time.time(), 0
        self.dark_since = None

    def gap(self, key, secs, now):
        if now - self.last.get(key, 0.0) >= secs:
            self.last[key] = now
            return True
        return False

    def update(self, w, now):
        say = self.sp.say

        for f, s, _ in sorted(w["potholes"], reverse=True)[:1]:
            if self.gap(f"pothole_{s}", 6, now):
                say(f"خد بالك، فيه حفرة {SIDE_PHRASE[s]}", urgent=True)

        if w["seq"] != self.last_seq:
            self.last_seq = w["seq"]
            biggest = max((v[1] for v in w["vehicles"]), default=0.0)
            self.veh_hist.append((now, biggest))
            while self.veh_hist and now - self.veh_hist[0][0] > 1.5:
                self.veh_hist.popleft()
        near = [v for v in w["vehicles"] if v[1] >= VEHICLE_MIN_FRAC]
        if near:
            name, f, s, _ = max(near, key=lambda v: v[1])
            t0, old = self.veh_hist[0] if self.veh_hist else (now, 0.0)
            if f >= 0.08 and old > 0 and f >= 1.4 * old and now - t0 >= 0.8 \
                    and self.gap("veh_approach", 4, now):
                say(f"خد بالك، {AR_NAMES[name]} بتقرب منك بسرعة", urgent=True)
            elif self.gap(f"veh_{name}_{s}", 10, now):
                say(f"خد بالك، فيه {AR_NAMES[name]} {SIDE_PHRASE[s]}", urgent=True)

        for name, f, s, _ in sorted(w["obstacles"], key=lambda o: -o[1])[:1]:
            if self.gap(f"obs_{name}_{s}", 10, now):
                say(f"فيه {AR_NAMES[name]} {SIDE_PHRASE[s]}")

        n = len(w["people"])
        if n != self.people_n:
            self.people_n, self.people_since = n, now
        if n == 0:
            self.people_said = 0
        elif n != self.people_said and now - self.people_since > 1.5 \
                and self.gap("people", 5, now):
            say(people_phrase(n, w["people"][0][1] if n == 1 else None))
            self.people_said = n

        c = w["light"]
        if c != self.light_prev:
            self.light_prev, self.light_since = c, now
        if c and c != self.light_said and now - self.light_since > 1.0:
            say(light_phrase(c), urgent=True)
            self.light_said = c
        if c is None and now - self.light_since > 5:
            self.light_said = None

        sig = tuple(sorted(w["money"].items()))
        if sig != self.sig:
            self.sig, self.sig_since = sig, now
        if not sig:
            self.spoken_sig = ()
        elif sig != self.spoken_sig and now - self.sig_since > 1.2:
            say(money_announcement(w["money"]))
            self.spoken_sig = sig

        if w["dark"]:
            if self.dark_since is None:
                self.dark_since = now
            elif now - self.dark_since > 2 and self.gap("dark", 20, now):
                say(DARK_PHRASE)
        else:
            self.dark_since = None


def static_phrases():
    """Phrases generated ahead of time so alerts play with no delay."""
    out = [READY_PHRASE, UNKNOWN_PHRASE, NO_POTHOLE_PHRASE, NO_VEHICLE_PHRASE, NO_PEOPLE_PHRASE,
           NO_LIGHT_PHRASE, EMPTY_WALLET_PHRASE, CLEARED_PHRASE, NO_MONEY_PHRASE, NOTHING_PHRASE,
           DARK_PHRASE, CLEAR_PATH_PHRASE, HELP_PHRASE, "ثانية واحدة"]
    out += [f"خد بالك، فيه حفرة {sp}" for sp in SIDE_PHRASE.values()]
    out += [f"خد بالك، فيه {AR_NAMES[v]} {sp}" for v in VEHICLES for sp in SIDE_PHRASE.values()]
    out += [f"خد بالك، {AR_NAMES[v]} بتقرب منك بسرعة" for v in VEHICLES]
    out += [people_phrase(1, s) for s in SIDE_PHRASE] + [people_phrase(n) for n in (2, 3)]
    out += [light_phrase(c) for c in ("red", "yellow", "green")]
    out += [f"فيه {AR_NAMES[o]} {sp}" for o in OBSTACLES for sp in SIDE_PHRASE.values()]
    out += [f"ده {p}" for p in sorted(set(MONEY_AR.values()))]
    return out


# ----------------------------- commands -----------------------------------
def _camera_job(kind, state, wallet, speaker):
    """Accurate money reading in the background (the video never freezes)."""
    def work():
        try:
            items = state["deep_scan"]() or state["money"]
        except Exception as e:
            print(f"[DEEP] {e}")
            items = state["money"]
        if not items:
            speaker.say(NO_MONEY_PHRASE, urgent=True)
        elif kind == "look":
            speaker.say(money_announcement(items), urgent=True)
        elif kind == "add":
            wallet.add(items)
            speaker.say(f"ضفت {' و'.join(items_phrases(items))}. {wallet_announcement(wallet.items)}",
                        urgent=True)
        else:
            wallet.remove(items)
            speaker.say(f"شيلت {' و'.join(items_phrases(items))}. {wallet_announcement(wallet.items)}",
                        urgent=True)
    speaker.say("ثانية واحدة", urgent=True)
    threading.Thread(target=work, daemon=True).start()



def run_intent(intent, text, state, wallet, brain, frame, speaker, reminders):
    """Executes a spoken command. Returns the Arabic reply to speak (or None)."""
    money = state["money"]
    if intent == "stop":
        speaker.stop()
        return None
    if intent == "repeat":
        return speaker.last_text or None
    if intent == "time":
        return time_phrase(datetime.now())
    if intent == "date":
        return date_phrase(datetime.now())
    if intent == "light":
        return light_phrase(state["light"]) if state["light"] else NO_LIGHT_PHRASE
    if intent == "vehicles":
        return vehicles_phrase(state)
    if intent == "path":
        return path_phrase(state)
    if intent == "read":
        brain.request("Read the text.", state, frame, task="read")
        return None
    if intent == "wallet_clear":
        wallet.clear()
        return CLEARED_PHRASE
    if intent == "wallet_query":
        return wallet_announcement(wallet.items)
    if intent == "wallet_set":
        amt = parse_amount(text)
        if not amt:
            return "قولي الجيب فيه كام"
        wallet.clear()
        wallet.add_amount(amt)
        return f"تمام، الجيب بقى {total_phrase(wallet.total())}"
    if intent == "wallet_add":
        amt = parse_amount(text)
        if amt:
            amt = round(amt * 2) / 2
            wallet.add_amount(amt)
            return f"ضفت {total_phrase(amt)}. معاك دلوقتي {total_phrase(wallet.total())}"
        _camera_job("add", state, wallet, speaker)
        return None
    if intent == "wallet_remove":
        amt = parse_amount(text)
        if amt:
            amt = round(amt * 2) / 2
            res = wallet.pay(amt)
            if res is None:
                return f"معاكش كفاية، الجيب فيه {total_phrase(wallet.total())} بس"
            change = items_total(res[1])
            extra = f" ورجعلك فكة {total_phrase(change)}." if change else ""
            return f"صرفت {total_phrase(amt)}.{extra} فاضل معاك {total_phrase(wallet.total())}"
        _camera_job("remove", state, wallet, speaker)
        return None
    if intent == "wallet_undo":
        if not wallet.undo():
            return "مفيش عمليات أرجعها"
        return f"رجعت آخر عملية. معاك دلوقتي {total_phrase(wallet.total())}"
    if intent == "wallet_history":
        ph = wallet.history_phrases()
        return "آخر العمليات: " + "، ".join(ph) if ph else "لسه مفيش عمليات"
    if intent == "spent":
        sp = wallet.spent_today()
        return f"صرفت النهارده {total_phrase(sp)}" if sp > 0 else "لسه مصرفتش حاجة النهارده"
    if intent == "timer":
        sec = parse_duration(text)
        if not sec:
            return "قولي هفكرك بعد قد إيه"
        reminders.append((time.time() + sec, sec))
        return f"تمام، هفكرك بعد {dur_phrase(sec)}"
    if intent == "timer_cancel":
        n = len(reminders)
        reminders.clear()
        return "لغيت المنبه" if n else "مفيش منبه شغال"
    if intent == "look_money":
        _camera_job("look", state, wallet, speaker)
        return None
    if intent == "pothole":
        if not state["potholes"]:
            return NO_POTHOLE_PHRASE
        f, s, _ = max(state["potholes"])
        return f"فيه حفرة {SIDE_PHRASE[s]}"
    if intent == "people":
        return people_summary(state["people"])
    if intent == "describe":
        if brain.available():
            brain.request("Describe what the camera sees.", state, frame, task="describe")
            return None
        return describe_world(state)
    if intent == "help":
        return HELP_PHRASE
    if intent == "ask_ai":
        brain.request(text, state, frame)
        return None
    return None


# ----------------------------- main ---------------------------------------
def main():
    custom = load_custom_model()
    coco = YOLO(str(COCO_MODEL if COCO_MODEL.exists() else "yolov8s.pt"))

    camera = Camera()
    camera.start()

    speaker = Speaker()
    speaker.prewarm(static_phrases())
    brain = Brain(speaker)
    wallet = Wallet()
    cmd_q = queue.Queue()
    listener = Listener(
        cmd_q, lambda: (speaker.busy() or time.time() - speaker.last_end < 0.7)
        and not ALLOW_INTERRUPT)

    vision = Vision(camera, custom, coco)
    vision.start()
    alerts = Alerts(speaker)
    reminders = []

    t0 = time.time()
    while camera.read()[0] is None:
        if camera.failed or time.time() - t0 > 8:
            sys.exit("Error: Could not read camera frame")
        time.sleep(0.05)

    speaker.say(READY_PHRASE)
    last_n, fps, t_prev, last_cmd = -1, 0.0, time.time(), "-"

    while True:
        frame, n = camera.read()
        if camera.failed:
            print("Error: Could not read camera frame")
            speaker.say(CAMERA_FAIL_PHRASE, urgent=True)
            time.sleep(3)
            break
        if frame is None or n == last_n:
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break
            continue
        last_n = n
        h, w = frame.shape[:2]

        world = vision.world
        state = dict(world, wallet_total=wallet.total())
        state["context"] = english_context(world, wallet.total())
        state["deep_scan"] = lambda f=frame: deep_scan(custom, f)

        # ---- spoken commands ----
        while not cmd_q.empty():
            alts = cmd_q.get()
            text = alts[0]
            intent = next((i for i in map(interpret, alts) if i), None)
            if intent is None:
                n_words = len(text.split())
                if brain.available() and n_words >= 3:
                    intent = "ask_ai"
                elif n_words >= 2:
                    speaker.say(UNKNOWN_PHRASE, urgent=True)
            last_cmd = intent or "unknown"
            reply = run_intent(intent, text, state, wallet, brain, frame, speaker, reminders)
            if reply:
                speaker.say(reply, urgent=True)

        now = time.time()
        alerts.update(world, now)
        for r in [r for r in reminders if r[0] <= now]:
            reminders.remove(r)
            speaker.say(f"المنبه رن، عدى {dur_phrase(r[1])}", urgent=True)

        # ---- draw ----
        output = frame.copy()
        for label, box, color in world["draw"]:
            draw_box(output, box, label, COLORS[color])

        dt = now - t_prev
        t_prev = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps
        mic = ("OFF" if not (listener.ok and listener.enabled)
               else "SPEAKING" if speaker.busy() else "LISTENING")
        put_text(output, f"FPS: {fps:.0f} | AI: {vision.fps:.1f}/s | MIC: {mic} | cmd: {last_cmd}",
                 (10, 30), (255, 220, 0), 0.6)
        put_text(output, f"Pocket: {wallet.total():g} EGP", (10, 62), (120, 255, 120), 0.75)
        total = items_total(world["money"])
        if total > 0:
            put_text(output, f"In view: {total:g} EGP", (10, 94), (0, 215, 255), 0.75)
        if world["people"]:
            put_text(output, f"People: {len(world['people'])}", (10, 126), (255, 140, 0), 0.75)
        if world["potholes"]:
            put_text(output, "WARNING: POTHOLE", (10, 158), (0, 0, 255), 0.9)
        lines = textwrap.wrap(brain.text, 80) if (
            brain.text and now - brain.stamp < 12) else []
        y = h - 40 - 28 * (len(lines) - 1) if lines else h - 40
        for line in lines:
            put_text(output, line, (10, y), (255, 255, 255), 0.6)
            y += 28
        put_text(output, "D describe | R read | F flip | M mic | V voice | S shot | Q quit",
                 (10, h - 10), (200, 200, 200), 0.5, 1)

        cv2.imshow("Smart Visual Assistant", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            brain.request("Describe what the camera sees.", state, frame, task="describe")
        elif key == ord("r"):
            brain.request("Read the text.", state, frame, task="read")
        elif key == ord("f"):
            camera.mirror = not camera.mirror
        elif key == ord("m"):
            listener.enabled = not listener.enabled
        elif key == ord("v"):
            speaker.enabled = not speaker.enabled
        elif key == ord("s"):
            name = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(DATA_DIR / name), output)
            print(f"[SAVED] {name}")

    vision.running = False
    camera.stop()
    cv2.destroyAllWindows()


def apply_settings():
    """Copy saved settings (settings.json) into the module settings."""
    global CAMERA_INDEX, MIRROR_FIX, ALLOW_INTERRUPT, MIC_DEVICE, VOICE
    if not SETTINGS_FILE.exists():
        return
    st = app_settings.load_settings()
    CAMERA_INDEX = int(st["camera_index"])
    MIRROR_FIX = bool(st["mirror"])
    ALLOW_INTERRUPT = bool(st["allow_interrupt"])
    MIC_DEVICE = st["mic_device"]
    VOICE = st["voice"]
    if st.get("api_key"):
        os.environ["ANTHROPIC_API_KEY"] = st["api_key"]


if __name__ == "__main__":
    if "--settings" in sys.argv or (FROZEN and not SETTINGS_FILE.exists()):
        app_settings.run_gui()
        if "--settings" in sys.argv:
            sys.exit(0)
    apply_settings()
    main()
