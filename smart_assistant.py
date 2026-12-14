"""Smart Visual Assistant (v6) - built for a blind / visually impaired user.

Always on: money, potholes, vehicles, obstacles, people (known faces by name),
traffic lights. It speaks Modern Standard Arabic, says WHERE things are (left /
ahead / right) and how close, warns about fast-approaching vehicles, and you can
TALK to it (Standard or Egyptian Arabic is understood).

Say (examples):
  "كم معي في الجيب؟"   "أضف خمسين جنيهاً"   "أنفقت عشرين جنيهاً"   "الجيب أصبح 500"
  "أضف هذه النقود" / "أزل هذه النقود"  (from the camera)   "كم هذه النقود؟"
  "تراجع عن آخر عملية"   "آخر العمليات"   "كم أنفقت اليوم؟"
  "صف لي ما حولي"   "اقرأ"   "هل أستطيع المشي؟"   "ما لون الإشارة؟"   "هل توجد سيارات؟"
  "من أمامي؟"   "احفظ هذا الوجه باسم أحمد"   "انس وجه أحمد"
  "كم الساعة؟"   "ما التاريخ؟"   "ذكرني بعد عشر دقائق"   "ألغ المنبه"   "كرر"   "اسكت"
  "يا مساعد ... (any question)"

Keys: D describe | R read text | F flip camera | M mic | V voice | W fullscreen | S shot | Q quit

Install:
  py -m pip install edge-tts sounddevice numpy opencv-python ultralytics
  py -m pip install SpeechRecognition anthropic   (optional)
Face recognition uses two small OpenCV models (YuNet + SFace). They are looked up in
./face_models and downloaded automatically the first time if they are missing.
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
import shutil
import sys
import textwrap
import threading
import time
import types
import urllib.request
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
FACE_DB_FILE = DATA_DIR / "faces.json"
FACE_MODEL_DIRS = [BASE_DIR / "face_models", DATA_DIR / "face_models", BASE_DIR / "models"]
FACE_PHOTO_DIRS = [BASE_DIR / "faces", DATA_DIR / "faces"]   # optional: Name.jpg or Name/ folders
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx")
FACE_MATCH = 0.363               # cosine similarity needed to call a face "known"
AUTO_SAVE = True                 # people who stay in view are saved automatically as 'familiar'
AUTO_SAVE_HITS, AUTO_SAVE_SECS = 40, 15
AUTO_NAME = "شخص مألوف"

CAMERA_INDEX = 0
MIRROR_FIX = True                # un-mirror the picture (press F to toggle live)
ALLOW_INTERRUPT = False          # True = mic stays open while it speaks (use headphones)
MONEY_CONF = 0.25                # banknotes (live view)
COIN_CONF = 0.22                # coins are harder, so a lower bar
POTHOLE_CONF = 0.55
COCO_CONF = 0.45
MAX_BOX_FRAC = 0.98               # old models draw a box around the WHOLE note
MIN_BOX_FRAC = 0.0004          # far-away notes are small (the zoom check removes noise)
MIN_COIN_FRAC = 0.00015
WINDOW, NEED = 6, 2              # a detection must appear in NEED of the last WINDOW passes
IMGSZ = 640
CUSTOM_IMGSZ = 1280 if HAS_CUDA else 960  # money model sees more detail (far money, small coins)
CAM_W, CAM_H = (1920, 1080) if HAS_CUDA else (1280, 720)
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

# Indoor / outdoor profiles. Outdoors the camera sees far more clutter, so money must
# pass a stricter confidence AND a zoomed re-check, and only street things are watched.
_COMMON = {"person", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light",
           "stop sign", "dog", "cat"}
PROFILES = {
    # sure = confidence above which a detection is trusted at once; below it (but above
    # note/coin) it must also pass the zoomed re-check.
    "indoor": dict(note=0.40, coin=0.30, sure=0.72, verify_need=0.35, need=2, coco_conf=0.45,
                   coco=_COMMON | {"chair", "couch", "bed", "dining table", "potted plant"},
                   obstacles={"chair", "couch", "bed", "dining table", "potted plant",
                              "bicycle", "dog"}),
    "outdoor": dict(note=0.50, coin=0.40, sure=0.80, verify_need=0.45, need=3, coco_conf=0.50,
                    coco=_COMMON | {"fire hydrant", "bench"},
                    obstacles={"bench", "fire hydrant", "bicycle", "dog"}),
}
OUTDOOR_HINTS = {"car", "bus", "truck", "motorcycle", "traffic light", "stop sign",
                 "fire hydrant", "bench"}

VOICE = "ar-SA-ZariyahNeural"    # Standard Arabic. Male: "ar-SA-HamedNeural"
VOICE_RATE = "+5%"
MIC_MIN_THRESHOLD = 250.0        # raise it if the mic picks up too much noise
MIC_DEVICE = None                # None = Windows default mic, or a device number from mic_test.py
GOOGLE_STT_KEY = "AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw"  # public key used by SpeechRecognition
CLAUDE_MODEL = "claude-sonnet-5-5"

FONT = cv2.FONT_HERSHEY_DUPLEX
COLORS = {"money": (60, 200, 255), "pothole": (60, 60, 255), "coco": (255, 170, 60),
          "known": (110, 220, 110), "unknown": (60, 160, 255)}

# ----------------------- spoken phrases (Modern Standard Arabic) ----------
MONEY_AR = {
    "half_pound_coin": "نصف جنيه", "0.5_coin": "نصف جنيه",
    "1_pound_note": "جنيه واحد", "1_note": "جنيه واحد",
    "1_pound_coin": "جنيه واحد", "1_coin": "جنيه واحد",
    "5_pound": "خمسة جنيهات", "5": "خمسة جنيهات",
    "10_pound": "عشرة جنيهات", "10_pound_new": "عشرة جنيهات", "10": "عشرة جنيهات", "10_new": "عشرة جنيهات",
    "20_pound": "عشرين جنيهاً", "20_pound_new": "عشرين جنيهاً", "20": "عشرين جنيهاً", "20_new": "عشرين جنيهاً",
    "50_pound": "خمسين جنيهاً", "50": "خمسين جنيهاً",
    "100_pound": "مئة جنيه", "100": "مئة جنيه",
    "200_pound": "مئتي جنيه", "200": "مئتي جنيه",
}
AR_NAMES = {"person": "شخص", "bicycle": "دراجة", "car": "سيارة", "motorcycle": "دراجة نارية",
            "bus": "حافلة", "truck": "شاحنة", "traffic light": "إشارة مرور",
            "fire hydrant": "صنبور حريق", "stop sign": "علامة قف", "bench": "مقعد",
            "cat": "قطة", "dog": "كلب", "chair": "كرسي", "couch": "أريكة",
            "potted plant": "نبتة", "bed": "سرير", "dining table": "طاولة"}
SIDE_PHRASE = {"left": "على يسارك", "right": "على يمينك", "center": "أمامك"}

READY_PHRASE = "المساعد جاهز"
WAIT_PHRASE = "لحظة من فضلك"
NOTHING_PHRASE = "لا أرى شيئاً مهماً أمامك"
UNKNOWN_PHRASE = "عذراً، لم أفهم. هل يمكنك الإعادة؟"
NO_POTHOLE_PHRASE = "لا توجد حفر أمامك"
NO_VEHICLE_PHRASE = "لا توجد سيارات أمامك"
NO_PEOPLE_PHRASE = "لا يوجد أحد أمامك"
NO_LIGHT_PHRASE = "لا أرى إشارة مرور أمامك"
EMPTY_WALLET_PHRASE = "الجيب فارغ"
CLEARED_PHRASE = "تم إفراغ الجيب"
NO_MONEY_PHRASE = "لا أرى نقوداً أمام الكاميرا"
DARK_PHRASE = "الكاميرا مظلمة أو مغطاة"
CAMERA_FAIL_PHRASE = "الكاميرا لا تعمل"
CLEAR_PATH_PHRASE = "لا أرى عوائق أمامك الآن، لكن تأكد بنفسك"
NEED_KEY_PHRASE = "أحتاج إلى مفتاح ANTHROPIC_API_KEY للإجابة عن هذا"
FACE_OFF_PHRASE = "ميزة التعرف على الوجوه غير متاحة حالياً"
ASK_NAME_PHRASE = "ما اسم هذا الشخص؟"
FACE_LOOK_PHRASE = "حسناً، انظر إلى الكاميرا وابقَ ثابتاً"
FACE_FAIL_PHRASE = "لم أتمكن من رؤية الوجه بوضوح، انظر إلى الكاميرا وحاول مجدداً"
HELP_PHRASE = ("أستطيع عدّ النقود، وإضافة المبالغ وإنفاقها من الجيب، والتعرف على الأشخاص بأسمائهم، "
               "وتحذيرك من الحفر والسيارات والعوائق، وقراءة إشارة المرور والنصوص، وإخبارك بالساعة والتاريخ، "
               "وتذكيرك بالمواعيد. جرّب أن تقول: صف لي ما حولي، أو اقرأ، أو هل أستطيع المشي.")

ONES = {1: "واحد", 2: "اثنان", 3: "ثلاثة", 4: "أربعة", 5: "خمسة", 6: "ستة", 7: "سبعة",
        8: "ثمانية", 9: "تسعة", 10: "عشرة", 11: "أحد عشر", 12: "اثنا عشر", 13: "ثلاثة عشر",
        14: "أربعة عشر", 15: "خمسة عشر", 16: "ستة عشر", 17: "سبعة عشر", 18: "ثمانية عشر",
        19: "تسعة عشر"}
TENS = {2: "عشرون", 3: "ثلاثون", 4: "أربعون", 5: "خمسون", 6: "ستون", 7: "سبعون",
        8: "ثمانون", 9: "تسعون"}
HUNDREDS = {1: "مئة", 2: "مئتان", 3: "ثلاثمئة", 4: "أربعمئة", 5: "خمسمئة", 6: "ستمئة",
            7: "سبعمئة", 8: "ثمانمئة", 9: "تسعمئة"}
# Egyptian number words: only used to UNDERSTAND what you say
ONES_EG = {1: "واحد", 2: "اتنين", 3: "تلاتة", 4: "أربعة", 5: "خمسة", 6: "ستة", 7: "سبعة",
           8: "تمانية", 9: "تسعة", 10: "عشرة", 11: "إحداشر", 12: "اتناشر", 13: "تلاتاشر",
           14: "أربعتاشر", 15: "خمستاشر", 16: "ستاشر", 17: "سبعتاشر", 18: "تمنتاشر",
           19: "تسعتاشر"}
TENS_EG = {2: "عشرين", 3: "تلاتين", 4: "أربعين", 5: "خمسين", 6: "ستين", 7: "سبعين",
           8: "تمانين", 9: "تسعين"}
HUNDREDS_EG = {1: "ميت", 2: "ميتين", 3: "تلتمية", 4: "ربعمية", 5: "خمسمية", 6: "ستمية",
               7: "سبعمية", 8: "تمنمية", 9: "تسعمية"}
HOUR_ORD = {1: "الواحدة", 2: "الثانية", 3: "الثالثة", 4: "الرابعة", 5: "الخامسة",
            6: "السادسة", 7: "السابعة", 8: "الثامنة", 9: "التاسعة", 10: "العاشرة",
            11: "الحادية عشرة", 12: "الثانية عشرة"}
WEEKDAYS = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
          "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def num_to_ar(n):
    """Integer -> Arabic words (up to 99,999; digits beyond that)."""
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
            parts.append("ألفان")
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


def _pound_word(n):
    if n == 1:
        return "جنيه واحد"
    if n == 2:
        return "جنيهان"
    last = n % 100
    if last == 0 or last in (1, 2):
        return "جنيه"
    return "جنيهات" if last <= 10 else "جنيهاً"


def total_phrase(total):
    whole = int(total)
    half = (total - whole) >= 0.5
    if half:
        if whole == 0:
            return "نصف جنيه"
        if whole == 1:
            return "جنيه ونصف"
        return f"{num_to_ar(whole)} {_pound_word(whole)} ونصف"
    if whole in (1, 2):
        return _pound_word(whole)
    return f"{num_to_ar(whole)} {_pound_word(whole)}"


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
        coin = "coin" in name or name.startswith("half")
        if coin:
            if count == 1:
                out.append(f"عملة معدنية من فئة {p}")
            elif count == 2:
                out.append(f"عملتان معدنيتان من فئة {p}")
            elif count <= 10:
                out.append(f"{num_to_ar(count)} عملات معدنية من فئة {p}")
            else:
                out.append(f"{num_to_ar(count)} عملة معدنية من فئة {p}")
        else:
            if count == 1:
                out.append(f"ورقة من فئة {p}")
            elif count == 2:
                out.append(f"ورقتان من فئة {p}")
            elif count <= 10:
                out.append(f"{num_to_ar(count)} ورقات من فئة {p}")
            else:
                out.append(f"{num_to_ar(count)} ورقة من فئة {p}")
    return out


def money_announcement(items, unsure=False):
    lead = "أعتقد أن " if unsure else ""
    phrases = items_phrases(items)
    if sum(items.values()) == 1:
        return f"{lead}هذه {phrases[0]}"
    return f"{lead}أمامك {' و'.join(phrases)}، والمجموع {total_phrase(items_total(items))}"


def wallet_announcement(items):
    total = items_total(items)
    if total <= 0:
        return EMPTY_WALLET_PHRASE
    phrases = items_phrases(items)
    if sum(items.values()) == 1:
        return f"معك {phrases[0]} في الجيب"
    return f"معك {' و'.join(phrases)} في الجيب، والمجموع {total_phrase(total)}"


def _count_people(n, side):
    sp = SIDE_PHRASE[side]
    if n == 1:
        return f"يوجد شخص {sp}"
    if n == 2:
        return f"يوجد شخصان {sp}"
    if n <= 10:
        return f"يوجد {num_to_ar(n)} أشخاص {sp}"
    return f"يوجد {n} شخصاً {sp}"


def known_phrase(known):
    by_side = defaultdict(list)
    for name, side, _ in known:
        by_side[side].append(name)
    return "، ".join(f"{' و'.join(names)} {SIDE_PHRASE[side]}" for side, names in by_side.items())


def strangers_phrase(strangers, faces_on):
    by_side = defaultdict(int)
    for _, side, _ in strangers:
        by_side[side] += 1
    parts = []
    for side, n in by_side.items():
        if not faces_on:
            parts.append(_count_people(n, side))
        elif n == 1:
            parts.append(f"شخص غير معروف {SIDE_PHRASE[side]}")
        elif n == 2:
            parts.append(f"شخصان غير معروفين {SIDE_PHRASE[side]}")
        else:
            parts.append(f"{num_to_ar(n)} أشخاص غير معروفين {SIDE_PHRASE[side]}")
    return "، ".join(parts)


def who_phrase(w):
    """Names the known people ("أحمد أمامك"), describes the others as unknown."""
    parts = [p for p in (known_phrase(w["known"]), strangers_phrase(w["strangers"], w["faces_on"])) if p]
    if not parts and w["people"]:
        n, side = len(w["people"]), w["people"][0][1]
        parts.append(f"يوجد شخص لا أرى وجهه {SIDE_PHRASE[side]}" if n == 1
                     else "يوجد عدة أشخاص لا أرى وجوههم")
    return "، ".join(parts) if parts else NO_PEOPLE_PHRASE


def dist_word(frac):
    return "قريب جداً" if frac >= 0.25 else "قريب" if frac >= 0.08 else ""


def object_phrase(name, frac, side):
    return f"يوجد {AR_NAMES.get(name, name)} {SIDE_PHRASE[side]} {dist_word(frac)}".strip()


def light_phrase(color):
    return {"red": "الإشارة حمراء، قف",
            "yellow": "الإشارة صفراء، انتظر",
            "green": "الإشارة خضراء، يمكنك العبور بحذر مع التأكد من السيارات"}.get(color, NO_LIGHT_PHRASE)


def vehicles_phrase(w):
    if not w["vehicles"]:
        return NO_VEHICLE_PHRASE
    items = sorted(w["vehicles"], key=lambda v: -v[1])[:3]
    return "، ".join(object_phrase(n, f, s) for n, f, s, _ in items)


def _lane_overlap(box, width):
    lanes = {"left": (0, 0.35 * width), "center": (0.35 * width, 0.65 * width),
             "right": (0.65 * width, width)}
    bw = max(1, box[2] - box[0])
    return {k: max(0, min(box[2], hi) - max(box[0], lo)) / bw for k, (lo, hi) in lanes.items()}


def lane_scores(w):
    """How blocked each third of the view is (0 = free)."""
    sc = {"left": 0.0, "center": 0.0, "right": 0.0}
    width = w.get("width", 1280)

    def add(box, frac, weight):
        strength = weight * min(1.0, frac * 8)
        for lane, share in _lane_overlap(box, width).items():
            sc[lane] += strength * share

    for f, _, b in w["potholes"]:
        add(b, f, 1.0)
    for _, f, _, b in w["vehicles"]:
        if f >= 0.03:
            add(b, f, 1.2)
    for _, f, _, b in w["obstacles"]:
        add(b, f, 0.8)
    for f, _, b in w["people"]:
        if f >= 0.04:
            add(b, f, 0.6)
    return sc


def lane_advice(w):
    """A steering hint when the way ahead is blocked, else None."""
    sc = lane_scores(w)
    if sc["center"] < 0.8:
        return None
    side = min(("left", "right"), key=lambda s: sc[s])
    if sc[side] < 0.4:
        return f"الأفضل أن تتجه قليلاً {'يساراً' if side == 'left' else 'يميناً'}"
    return "الطريق مسدود من كل الجهات، توقف وانتظر"


def path_phrase(w):
    threats = []
    for f, s, _ in w["potholes"]:
        if s == "center":
            threats.append("توجد حفرة أمامك")
    for name, f, s, _ in w["vehicles"]:
        if s == "center" or f >= 0.08:
            threats.append(object_phrase(name, f, s))
    for name, f, s, _ in w["obstacles"]:
        if s == "center":
            threats.append(object_phrase(name, f, s))
    for f, s, _ in w["people"]:
        if s == "center" and f >= 0.05:
            threats.append("يوجد شخص أمامك")
    if not threats:
        return CLEAR_PATH_PHRASE
    advice = lane_advice(w)
    return "انتبه، " + "، ".join(threats[:3]) + (f". {advice}" if advice else "")


def describe_world(w):
    parts = []
    for f, s, _ in sorted(w["potholes"], reverse=True)[:2]:
        parts.append(f"توجد حفرة {SIDE_PHRASE[s]}")
    for name, f, s, _ in sorted(w["vehicles"], key=lambda v: -v[1])[:3]:
        parts.append(object_phrase(name, f, s))
    for name, f, s, _ in sorted(w["obstacles"], key=lambda v: -v[1])[:3]:
        parts.append(object_phrase(name, f, s))
    if w["known"] or w["strangers"]:
        parts.append(who_phrase(w))
    if w["light"]:
        parts.append(light_phrase(w["light"]))
    if w["money"]:
        parts.append(money_announcement(w["money"]))
    return "، ".join(parts) if parts else NOTHING_PHRASE


def time_phrase(now):
    h, m = now.hour % 12 or 12, now.minute
    nh = (now.hour + 1) % 12 or 12
    if m == 0:
        return f"الساعة الآن {HOUR_ORD[h]} تماماً"
    if m == 15:
        return f"الساعة الآن {HOUR_ORD[h]} والربع"
    if m == 30:
        return f"الساعة الآن {HOUR_ORD[h]} والنصف"
    if m == 45:
        return f"الساعة الآن {HOUR_ORD[nh]} إلا ربعاً"
    mins = ("ودقيقة واحدة" if m == 1 else "ودقيقتان" if m == 2 else
            f"و{num_to_ar(m)} دقائق" if m <= 10 else f"و{num_to_ar(m)} دقيقة")
    return f"الساعة الآن {HOUR_ORD[h]} {mins}"


def date_phrase(now):
    return f"اليوم {WEEKDAYS[now.weekday()]}، {num_to_ar(now.day)} {MONTHS[now.month - 1]}"


def english_context(w, wallet_total):
    side = {"left": "left", "right": "right", "center": "ahead"}

    def dist(f):
        return "very close" if f >= 0.25 else "close" if f >= 0.08 else "far"

    parts = []
    if w["people"]:
        parts.append("people: " + ", ".join(f"{side[s]} ({dist(f)})" for f, s, _ in w["people"]))
    if w["known"]:
        parts.append(f"known people recognised: {len(w['known'])}")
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


# ----------------------- understanding Arabic (Standard + Egyptian) -------
def norm(text):
    t = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        t = t.replace(a, b)
    return re.sub(r"[^\w\s]", " ", t.lower()).strip()


_NUM = {}
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _num_words():
    if not _NUM:
        for table, mult in ((ONES_EG, 1), (TENS_EG, 10), (HUNDREDS_EG, 100),
                            (ONES, 1), (TENS, 10), (HUNDREDS, 100)):
            for k, v in table.items():
                _NUM[norm(v)] = k * mult
        extra = {"ميه": 100, "مايه": 100, "ميتن": 200, "اثنين": 2, "اثنا": 2, "احد": 1,
                 "ثلاثه": 3, "تلات": 3, "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "تمن": 8,
                 "تسع": 9, "عشر": 10, "ثمانيه": 8, "واحده": 1, "نص": 0.5, "نصف": 0.5,
                 "ربع": 0.25, "تلتميه": 300, "تلتمايه": 300,
                 "مئه": 100, "مائه": 100, "مئتين": 200, "مائتين": 200, "مئتان": 200,
                 "مائتان": 200, "ثلاثمائه": 300, "اربعمائه": 400, "خمسمائه": 500,
                 "ستمائه": 600, "سبعمائه": 700, "ثمانمائه": 800, "تسعمائه": 900,
                 "عشرين": 20, "ثلاثين": 30, "اربعين": 40, "ثمانين": 80}
        _NUM.update({norm(k): v for k, v in extra.items()})
    return _NUM


def parse_amount(text):
    """Digits or Arabic number words -> float ('خمسين' -> 50, 'مئة وخمسون' -> 150), else None."""
    t = norm(text).translate(_ARABIC_DIGITS)
    m = re.search(r"\d+(?:[.,]\d+)?", t)
    if m:
        return float(m.group().replace(",", ".")) or None
    nums = _num_words()
    thousands = ("الف", "الاف", "ألف")
    total = cur = 0.0
    found = False
    for tok in t.split():
        w = tok[1:] if tok.startswith("و") and (tok[1:] in nums or tok[1:] in thousands
                                                 or tok[1:] in ("الفين", "الفان")) else tok
        if w in thousands:
            total += (cur or 1) * 1000
            cur, found = 0.0, True
        elif w in ("الفين", "الفان"):
            total += 2000
            found = True
        elif w in nums:
            cur += nums[w]
            found = True
    value = total + cur
    return value if found and value > 0 else None


def parse_duration(text):
    """'بعد عشر دقائق' -> 600 seconds, 'نصف ساعة' -> 1800, or None."""
    t = norm(text)
    amount = parse_amount(text)
    if amount is None:
        amount = 2 if ("ساعتين" in t or "دقيقتين" in t or "ساعتان" in t or "دقيقتان" in t) \
            else 1 if ("ساع" in t or "دقيق" in t) else None
    if amount is None:
        return None
    if "ساع" in t:
        return int(amount * 3600)
    if "ثاني" in t or "ثواني" in t or "ثوان" in t:
        return int(amount)
    return int(amount * 60)


def dur_phrase(sec):
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append("ساعة" if h == 1 else "ساعتان" if h == 2 else f"{num_to_ar(h)} ساعات")
    if m:
        parts.append("دقيقة" if m == 1 else "دقيقتان" if m == 2 else
                     f"{num_to_ar(m)} دقائق" if m <= 10 else f"{num_to_ar(m)} دقيقة")
    if s:
        parts.append("ثانية" if s == 1 else "ثانيتان" if s == 2 else
                     f"{num_to_ar(s)} ثوانٍ" if s <= 10 else f"{num_to_ar(s)} ثانية")
    return " و".join(parts) or "لحظة"


NAME_MARKERS = {"باسم", "اسمه", "اسمها", "اسم", "اسمي", "سمه", "سميه", "سمها"}
FORGET_MARKERS = {"وجه", "الوجه", "شخص", "الشخص", "باسم", "اسم", "وجوه"}


def extract_name(text, markers=NAME_MARKERS, last=False):
    """The words after 'باسم' / 'اسمه' ... ('' if none)."""
    toks = text.split()
    idx = [i for i, t in enumerate(toks) if norm(t) in markers]
    if not idx:
        return ""
    i = idx[-1] if last else idx[0]
    return " ".join(toks[i + 1:]).strip()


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
    """Arabic sentence (Standard or Egyptian) -> intent name (or None)."""
    t = norm(text)
    v = _variants(t)

    def has(*stems):
        stems = [norm(s) for s in stems]
        return any(_match(x, s) for x in v for s in stems)

    def exact(*words):
        words = [norm(w) for w in words]
        return any(x in words for x in v)

    if has("فكرني", "ذكرني", "منبه", "عداد", "نبهني", "مؤقت", "نبهنى"):
        return "timer_cancel" if has("الغي", "الغ", "وقف", "اوقف", "امسح") else "timer"
    if has("خلفيات", "خلفيه"):
        if has("اوقف", "وقف", "ايقاف", "انهي", "كفايه"):
            return "harvest_off"
        if has("ابدا", "شغل", "جمع", "سجل"):
            return "harvest_on"
    if has("خطا", "غلط", "خاطئ"):
        return "false_alarm"
    if has("تلقائي"):
        return "scene_auto"
    if has("وضع", "انا") and has("خارج", "شارع", "برا"):
        return "scene_outdoor"
    if has("وضع", "انا") and has("داخل", "بيت", "منزل", "غرفه", "شقه"):
        return "scene_indoor"
    if exact("اسكت", "كفايه", "وقف", "بس", "اهدا", "توقف", "اصمت", "صمت") or has("اسكت", "اصمت"):
        return "stop"
    if has("كرر", "كرري") or exact("اعد", "تاني", "مجددا", "اعاده"):
        return "repeat"
    if has("احفظ", "تعرف", "تعرفي", "تذكر") and has("وجه", "شخص", "هذا", "هذه", "باسم", "اسم"):
        return "face_enroll"
    if has("انس", "انسي", "احذف", "شيل", "امسح", "ازل") and has("وجه", "وجوه"):
        return "face_forget"
    if has("ساعه") or (has("وقت") and exact("كام", "كم")):
        return "time"
    if has("تاريخ", "نهارده") and not has("صرفت", "صرف", "مصروف", "مصاريف", "انفقت"):
        return "date"
    if has("اشار"):
        return "light"
    if has("عربي", "سيار", "مركب"):
        return "vehicles"
    if has("امشي", "امش", "مشي", "اتحرك", "سالك", "طريق", "امان", "اسير", "اتقدم"):
        return "path"
    if has("اقرا", "اقري", "اقرء", "مكتوب"):
        return "read"
    if has("فضي", "امسح", "صفر", "فاضي", "افرغ", "فرغ") and has("جيب", "محفظ"):
        return "wallet_clear"
    if has("اضبط", "ظبط", "خلي", "بقي", "اجعل", "اصبح") and has("جيب", "محفظ"):
        return "wallet_set"
    if has("ارجع", "تراجع", "الغي", "الغ", "استرجع"):
        return "wallet_undo"
    if has("عمليات", "حركات", "كشف"):
        return "wallet_history"
    if has("مصروف", "مصاريف") or (has("صرفت", "صرف", "انفقت", "انفق") and exact("كام", "كم")):
        return "spent"
    if has("جيب", "محفظ", "معايا", "معاي", "معي", "بقالي", "عندي", "فلوسي", "لدي", "املك") and \
            exact("كام", "كم", "اجمالي", "مجموع", "كميه", "قد"):
        return "wallet_query"
    if has("ضيف", "اضيف", "اضف", "زود", "حط", "اضاف", "سجل", "خزن") or exact("ضع", "زد"):
        return "wallet_add"
    if has("شيل", "اشيل", "صرف", "دفعت", "نقص", "اخصم", "طلع", "ادفع", "انفق", "اسحب", "ازل"):
        return "wallet_remove"
    if has("حفر"):
        return "pothole"
    if has("شخص", "اشخاص", "ناس") or exact("مين", "حد") or \
            (exact("من") and has("هذا", "هذه", "امام", "قدام", "هنا", "حولي")):
        return "people"
    if has("وصف", "اوصف", "حوالي", "حولي") or exact("صف") or \
            (exact("ايه", "اي", "ماذا", "ما") and has("قدام", "امام")):
        return "describe"
    if exact("كام", "بكام", "كم") and has("ده", "دي", "دول", "قدام", "هنا", "فلوس", "هذه", "هذا",
                                         "امام", "نقود", "ورقه", "عمله"):
        return "look_money"
    if has("مساعده", "ساعد", "نجده", "تقدر", "تستطيع") or \
            (exact("تعمل", "تفعل", "تستطيع") and exact("ايه", "ماذا", "شو")):
        return "help"
    if has("مساعد", "كلود"):
        return "ask_ai"
    return None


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
                out.append(f"أضفت {total_phrase(h['amount'])}")
            elif h["op"] == "remove":
                out.append(f"أنفقت {total_phrase(h['amount'])}")
            else:
                out.append("أفرغت الجيب")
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
        self.speaker.say(WAIT_PHRASE, urgent=True)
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
                "You are the voice of a smart assistant for a blind Arabic-speaking user wearing a "
                f"camera. Detector info: {state.get('context', '')}\n{instruction}\n"
                "Reply with exactly two parts separated by '|||': first the answer in English, "
                "then the same answer in clear Modern Standard Arabic (Fusha, no diacritics).")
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


# ----------------------------- UI (modern HUD drawn with Pillow) ----------
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_AR_SHAPING = True
except Exception:
    HAS_AR_SHAPING = False

_AR_RE = re.compile(r"[\u0600-\u06FF]")
SIDE_EN = {"left": "LEFT", "right": "RIGHT", "center": "AHEAD"}


def ui_text(text):
    """Text that can be drawn. Arabic names need arabic-reshaper + python-bidi (else None)."""
    if _AR_RE.search(text):
        return get_display(arabic_reshaper.reshape(text)) if HAS_AR_SHAPING else None
    return text


def _font(size, bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size, layout_engine=ImageFont.Layout.BASIC)
        except (OSError, AttributeError):
            continue
    return ImageFont.load_default()


def alert_banner(w):
    """The most important current warning as (text, RGB color), or None."""
    if w["potholes"]:
        return f"POTHOLE {SIDE_EN[max(w['potholes'])[1]]}", (220, 60, 60)
    near = [v for v in w["vehicles"] if v[1] >= 0.08]
    if near:
        name, _, side, _ = max(near, key=lambda v: v[1])
        return f"{name.upper()} {SIDE_EN[side]}", (220, 60, 60)
    centre = [o for o in w["obstacles"] if o[2] == "center"]
    if centre:
        return f"{centre[0][0].upper()} AHEAD", (230, 120, 40)
    if w["light"]:
        col = {"red": (220, 60, 60), "yellow": (240, 190, 30), "green": (60, 170, 80)}[w["light"]]
        return f"TRAFFIC LIGHT {w['light'].upper()}", col
    return None


class Ui:
    """Glass-style HUD: rounded cards, anti-aliased text, status pills. No keyboard hints."""
    W, H = 1280, 720
    PANEL = (14, 16, 24)

    def __init__(self):
        self.f_tiny, self.f_small, self.f_med = _font(14), _font(16), _font(20)
        self.f_label, self.f_title = _font(16, True), _font(20, True)
        self.f_big, self.f_banner = _font(44, True), _font(30, True)

    @staticmethod
    def _size(d, text, font):
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        return r - l, b - t, t

    def _card(self, d, x, y, w, h, alpha=170):
        d.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=self.PANEL + (alpha,))

    def _status(self, d, x, y, text, color, width):
        tw, th, off = self._size(d, text, self.f_small)
        h = th + 16
        d.rounded_rectangle((x, y, x + width, y + h), radius=h // 2, fill=self.PANEL + (200,))
        d.ellipse((x + 12, y + h // 2 - 5, x + 22, y + h // 2 + 5), fill=color + (255,))
        d.text((x + 30, y + 8 - off), text, font=self.f_small, fill=(235, 235, 240, 255))

    def _box(self, d, box, label, rgb):
        x1, y1, x2, y2 = box
        d.rounded_rectangle((x1, y1, x2, y2), radius=10, outline=rgb + (255,), width=3)
        tw, th, off = self._size(d, label, self.f_label)
        ph = th + 12
        ty = y1 - ph - 4 if y1 - ph - 4 > 2 else y1 + 4
        d.rounded_rectangle((x1, ty, x1 + tw + 18, ty + ph), radius=ph // 2, fill=rgb + (235,))
        d.text((x1 + 9, ty + 6 - off), label, font=self.f_label, fill=(18, 18, 22, 255))

    def render(self, frame, s):
        W, H = self.W, self.H
        fh, fw = frame.shape[:2]
        img = frame if (fw, fh) == (W, H) else cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        sx, sy = W / fw, H / fh
        base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        w = s["world"]

        def scaled(b):
            return int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)

        if s["debug"]:
            for _, conf, box, why in w["rejected"]:
                x1, y1, x2, y2 = scaled(box)
                d.rounded_rectangle((x1, y1, x2, y2), radius=6, outline=(170, 170, 170, 210), width=2)
                d.text((x1 + 4, y1 + 3), f"{why} {conf * 100:.0f}%", font=self.f_tiny,
                       fill=(210, 210, 210, 255))
        for label, box, key in w["draw"]:
            text = ui_text(label) or ("Known" if key == "known" else label)
            self._box(d, scaled(box), text, COLORS[key][::-1])

        # ---- top left: title ----
        title = "SMART ASSISTANT"
        tw, th, off = self._size(d, title, self.f_title)
        self._card(d, 20, 16, tw + 50, th + 20, 190)
        d.ellipse((34, 16 + (th + 20) // 2 - 5, 44, 16 + (th + 20) // 2 + 5), fill=(90, 200, 110, 255))
        d.text((54, 26 - off), title, font=self.f_title, fill=(245, 245, 248, 255))

        # ---- top right: status pills + mic level ----
        mic_col = {"LISTENING": (90, 200, 110), "SPEAKING": (80, 160, 255), "OFF": (130, 130, 130)}[s["mic"]]
        items = [(f"Mic {s['mic'].title()}", mic_col),
                 ("Voice On" if s["voice_on"] else "Voice Off", (90, 200, 110) if s["voice_on"] else (130, 130, 130))]
        items += list(s["pills"])
        x = W - 20
        for text, col in reversed(items):
            wd = self._size(d, text, self.f_small)[0] + 44
            x -= wd
            self._status(d, x, 16, text, col, wd)
            x -= 8
        ratio = min(1.0, s["level"] / max(s["thr"] * 3, 1.0))
        bx = x - 58
        d.rounded_rectangle((bx - 8, 16, bx + 54, 16 + 36), radius=18, fill=self.PANEL + (200,))
        for i in range(7):
            bh = 5 + i * 3
            on = ratio > i / 7.0
            d.rounded_rectangle((bx + i * 8, 34 - bh // 2, bx + i * 8 + 4, 34 + bh // 2), radius=2,
                                fill=((90, 220, 120, 255) if on else (80, 84, 96, 255)))

        # ---- left cards ----
        y = 70
        self._card(d, 20, y, 270, 98)
        d.text((38, y + 12), "POCKET", font=self.f_tiny, fill=(160, 165, 180, 255))
        value = f"{s['pocket']:g}"
        d.text((38, y + 32), value, font=self.f_big, fill=(120, 230, 140, 255))
        vw = self._size(d, value, self.f_big)[0]
        d.text((46 + vw, y + 58), "EGP", font=self.f_med, fill=(170, 175, 190, 255))
        y += 110
        in_view = items_total(w["money"])
        if in_view > 0:
            self._card(d, 20, y, 270, 98)
            d.text((38, y + 12), "IN VIEW", font=self.f_tiny, fill=(160, 165, 180, 255))
            value = f"{in_view:g}"
            d.text((38, y + 32), value, font=self.f_big, fill=(255, 205, 80, 255))
            vw = self._size(d, value, self.f_big)[0]
            d.text((46 + vw, y + 58), "EGP", font=self.f_med, fill=(170, 175, 190, 255))
            y += 110
        rows = [(ui_text(n) or "Known person", (120, 225, 130)) for n, _, _ in w["known"][:4]]
        if w["strangers"]:
            rows.append((f"{len(w['strangers'])} unknown", (255, 175, 80)))
        if not rows and w["people"]:
            rows.append((f"{len(w['people'])} person" + ("s" if len(w["people"]) > 1 else ""), (200, 205, 215)))
        if rows:
            self._card(d, 20, y, 270, 46 + 30 * len(rows))
            d.text((38, y + 12), "PEOPLE", font=self.f_tiny, fill=(160, 165, 180, 255))
            for i, (text, col) in enumerate(rows):
                d.ellipse((38, y + 46 + 30 * i + 8, 48, y + 46 + 30 * i + 18), fill=col + (255,))
                d.text((58, y + 44 + 30 * i), text, font=self.f_med, fill=(240, 240, 245, 255))

        # ---- alert banner ----
        banner = alert_banner(w)
        if banner:
            text, col = banner
            tw, th, off = self._size(d, text, self.f_banner)
            x0 = (W - tw) // 2
            d.rounded_rectangle((x0 - 30, 66, x0 + tw + 30, 66 + th + 28), radius=(th + 28) // 2,
                                fill=col + (225,))
            d.text((x0, 80 - off), text, font=self.f_banner, fill=(255, 255, 255, 255))

        # ---- bottom: AI caption + last heard sentence ----
        lines = textwrap.wrap(s["caption"], 100) if s["caption"] else []
        bottom = H - 20
        if lines:
            ph = 22 + 28 * len(lines)
            self._card(d, 20, bottom - ph, W - 40, ph, 185)
            for i, line in enumerate(lines):
                d.text((38, bottom - ph + 12 + 28 * i), line, font=self.f_med, fill=(245, 245, 248, 255))
            bottom -= ph + 10
        if s["heard"]:
            shown = ui_text(s["heard"][:70]) or f"({s['intent']})"
            hw = self._size(d, shown, self.f_med)[0] + 80
            self._card(d, 20, bottom - 40, hw, 40, 185)
            d.text((36, bottom - 31), "HEARD", font=self.f_tiny, fill=(130, 190, 255, 255))
            d.text((90, bottom - 34), shown, font=self.f_med, fill=(245, 245, 248, 255))
        if s["debug"]:
            d.text((W // 2 - 40, H - 28), "DEBUG VIEW", font=self.f_tiny, fill=(200, 200, 200, 255))

        out = Image.alpha_composite(base, layer).convert("RGB")
        return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


class Stabilizer:
    """Keeps a detection only if it is seen consistently over several passes."""

    def __init__(self):
        self.hist = defaultdict(lambda: deque(maxlen=WINDOW))
        self.last = {}
        self.need = NEED

    def update(self, dets):
        for name in set(self.hist) | set(dets):
            self.hist[name].append(len(dets.get(name, [])))
            if name in dets:
                self.last[name] = dets[name]
        confirmed = {}
        for name, h in self.hist.items():
            if sum(1 for c in h if c > 0) >= self.need and name in self.last:
                count = max(1, sorted(h)[len(h) // 2])
                confirmed[name] = self.last[name][:count]
        return confirmed


# ----------------------------- detection ----------------------------------
def load_custom_model():
    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit("No trained model found. Train first (train_pro.py).")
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


def verify_money(model, frame, name, box, need):
    """Re-check a money detection on a zoomed crop: real money survives, background noise does not."""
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
    return any(model.names[int(b.cls[0])] == name and float(b.conf[0]) >= need for b in res.boxes)


def detect_custom(model, frame, profile):
  """-> (accepted detections, rejected list for the debug view, one-line diagnosis)."""
  h, w = frame.shape[:2]
  frame_area = h * w
  with MODEL_LOCK:
    res = model(
        frame,
        conf=0.15,
        iou=0.5,
        agnostic_nms=True,
        max_det=20,
        **infer_kwargs(CUSTOM_IMGSZ),
    )[0]
  cands, rejected, raw = [], [], []
  for b in res.boxes:
    name = model.names[int(b.cls[0])]
    if name == "pothole":
      continue  # the pothole class has no training data yet
    conf = float(b.conf[0])
    x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
    box = (x1, y1, x2, y2)
    frac = (x2 - x1) * (y2 - y1) / frame_area
    coin = is_coin(name)
    min_conf = profile["coin"] if coin else profile["note"]
    if conf < min_conf:
      rejected.append((name, conf, box, "low"))
      raw.append((conf, name, frac, "confidence too low"))
    elif frac > MAX_BOX_FRAC or frac < (
        MIN_COIN_FRAC if coin else MIN_BOX_FRAC
    ):
      rejected.append((name, conf, box, "size"))
      raw.append((conf, name, frac, "box size rejected"))
    else:
      cands.append((conf, name, box, frac))
  cands.sort(reverse=True)
  dets = defaultdict(list)
  for i, (conf, name, box, frac) in enumerate(cands):
    sure_req = max(profile["sure"], 0.72)
    max_frac = min(MAX_BOX_FRAC, 0.75 if not is_coin(name) else 0.45)
    if conf >= sure_req and frac <= max_frac:
      status = "ACCEPTED"
    elif i < 8 and conf >= 0.25 and verify_money(
        model, frame, name, box, max(0.20, profile["verify_need"] - 0.12)
    ):
      status = "ACCEPTED (zoom check)"
    else:
      rejected.append((name, conf, box, "unverified"))
      raw.append((conf, name, frac, "failed zoom check"))
      continue
    dets[name].append((conf, box))
    raw.append((conf, name, frac, status))
  diag = ""
  if raw:
    conf, name, frac, status = max(raw)
    diag = f"best candidate: {name} {conf:.2f} size={frac:.4f} -> {status}"
  return dets, rejected[:10], diag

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


def detect_coco(model, frame, profile):
    ids = [i for i, n in COCO_KEEP.items() if n in profile["coco"]]
    res = model(frame, conf=profile["coco_conf"], iou=0.5, classes=ids,
                max_det=20, **infer_kwargs())[0]
    dets = defaultdict(list)
    for b in res.boxes:
        name = COCO_KEEP[int(b.cls[0])]
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        dets[name].append((float(b.conf[0]), (x1, y1, x2, y2)))
    for v in dets.values():
        v.sort(reverse=True)
    return dets


class Scene:
    """Indoor / outdoor: automatic (sky colour + street objects) or forced by you."""

    def __init__(self):
        self.manual = None
        self.auto = "indoor"
        self.votes = deque(maxlen=8)

    @property
    def mode(self):
        return self.manual or self.auto

    def update(self, frame, coco_d):
        top = cv2.resize(frame, (64, 36))[:12].astype(np.int16)
        b, g, r = top[..., 0], top[..., 1], top[..., 2]
        sky = float(np.mean((b > r + 12) & (b >= g - 5) & (b + g + r > 390)))
        self.votes.append(sky > 0.45 or any(n in OUTDOOR_HINTS for n in coco_d))
        n = sum(self.votes)
        if n >= 5:
            self.auto = "outdoor"
        elif n <= 1:
            self.auto = "indoor"


def save_negative(frame, tag="neg"):
    """Saves a frame with an EMPTY label: 'nothing to detect here'. train_pro.py learns from it."""
    base = DATA_DIR / "dataset_daily_v2" / "train"
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "labels").mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    cv2.imwrite(str(base / "images" / f"{stem}.jpg"), frame)
    (base / "labels" / f"{stem}.txt").write_text("", encoding="utf-8")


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


# ----------------------------- face recognition ---------------------------
def _find_face_model(key):
    for d in FACE_MODEL_DIRS:
        if d.is_dir():
            for f in d.iterdir():
                if key in f.name.lower() and f.suffix.lower() == ".onnx":
                    return f
    return None


def _get_face_model(key, url):
    found = _find_face_model(key)
    if found:
        return found
    dest = DATA_DIR / "face_models" / url.rsplit("/", 1)[-1]
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[FACE] downloading {dest.name} (first run only) ...")
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=90) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
        return dest
    except Exception as e:
        print(f"[FACE] could not download {dest.name}: {e}\n"
              f"       Download it manually from {url}\n"
              f"       and put it in {BASE_DIR / 'face_models'}")
        return None


class FaceEngine:
    """Detects faces (YuNet) and recognises saved people (SFace). Names live in faces.json."""

    def __init__(self):
        self.ok = False
        self.db = {}
        self.lock = threading.Lock()
        self.det = self.rec = None
        self.clusters = []       # unknown faces seen again and again (maybe someone next to you)
        self.events = []         # spoken once by the main loop

    def setup(self):
        det_path = _get_face_model("yunet", YUNET_URL)
        rec_path = _get_face_model("sface", SFACE_URL)
        if not det_path or not rec_path:
            print("[FACE] face recognition is OFF (models missing)")
            return
        try:
            self.det = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), 0.8, 0.3, 10)
            self.rec = cv2.FaceRecognizerSF.create(str(rec_path), "")
        except Exception as e:
            print(f"[FACE] cannot start face models: {e}")
            return
        self._load()
        self.ok = True
        self.import_photos()
        print(f"[FACE] ready, {len(self.db)} known people")

    def _load(self):
        try:
            data = json.loads(FACE_DB_FILE.read_text(encoding="utf-8"))
            self.db = {n: [np.array(f, np.float32).reshape(1, -1) for f in fs]
                       for n, fs in data.items()}
        except Exception:
            self.db = {}

    def _save(self):
        try:
            FACE_DB_FILE.write_text(json.dumps(
                {n: [f.flatten().tolist() for f in fs] for n, fs in self.db.items()},
                ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print(f"[FACE] cannot save: {e}")

    def analyse(self, frame):
        """-> list of (box, feature, name or None, score) for the faces in the frame."""
        h, w = frame.shape[:2]
        scale = min(1.0, 640.0 / w)
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        out = []
        if faces is None:
            return out
        for row in faces[:6]:
            row = row.copy()
            row[:14] /= scale
            try:
                feat = self.rec.feature(self.rec.alignCrop(frame, row))
            except Exception:
                continue
            x, y, bw, bh = row[:4]
            box = (int(max(x, 0)), int(max(y, 0)), int(x + bw), int(y + bh))
            name, score = self.identify(feat)
            out.append((box, feat, name, score))
        return out

    def identify(self, feat):
        best, best_s = None, 0.0
        with self.lock:
            items = list(self.db.items())
        for name, feats in items:
            s = max(self.rec.match(feat, f, cv2.FaceRecognizerSF_FR_COSINE) for f in feats)
            if s > best_s:
                best, best_s = name, s
        return (best, best_s) if best_s >= FACE_MATCH else (None, best_s)

    def add(self, name, feats):
        with self.lock:
            self.db[name] = (self.db.get(name, []) + [f.copy() for f in feats])[-12:]
        self._save()

    def remove(self, name):
        key = norm(name)
        with self.lock:
            hit = next((n for n in self.db
                        if norm(n) == key or difflib.SequenceMatcher(None, norm(n), key).ratio() >= 0.8), None)
            if hit:
                del self.db[hit]
        if hit:
            self._save()
        return hit

    def _auto_name(self):
        used = set()
        for n in self.db:
            if n.startswith(AUTO_NAME):
                m = re.search(r"(\d+)$", n)
                used.add(int(m.group(1)) if m else 1)
        k = 1
        while k in used:
            k += 1
        return AUTO_NAME if k == 1 else f"{AUTO_NAME} {k}"

    def observe(self, feats, now):
        """Unknown faces that keep showing up (someone sitting next to you) become 'familiar'."""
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
                name = self._auto_name()
                self.add(name, c["feats"])
                self.clusters.remove(c)
                self.events.append(name)
                print(f"[FACE] saved a familiar person as '{name}'")
            elif now - c["last"] > 90:
                self.clusters.remove(c)

    def rename(self, old, new):
        with self.lock:
            feats = self.db.pop(old, [])
            self.db[new] = (self.db.get(new, []) + feats)[-12:]
        self._save()

    def import_photos(self):
        """Optional: faces/Ahmed.jpg or faces/Ahmed/*.jpg -> saved as 'Ahmed' (only new names)."""
        exts = {".jpg", ".jpeg", ".png"}
        for folder in FACE_PHOTO_DIRS:
            if not folder.is_dir():
                continue
            for entry in sorted(folder.iterdir()):
                if entry.is_dir():
                    name, files = entry.name, [p for p in entry.iterdir() if p.suffix.lower() in exts]
                elif entry.suffix.lower() in exts:
                    name, files = re.sub(r"[_\-\s]*\d+$", "", entry.stem), [entry]
                else:
                    continue
                if not name or name in self.db:
                    continue
                feats = []
                for p in files:
                    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
                    found = self.analyse(img) if img is not None else []
                    if found:
                        feats.append(max(found, key=lambda r: (r[0][2] - r[0][0]) * (r[0][3] - r[0][1]))[1])
                if feats:
                    self.add(name, feats)
                    print(f"[FACE] imported {name} ({len(feats)} photos)")


class FaceTracker:
    """Names are trusted only after 2 of the last 5 passes; unknown faces are counted smoothly."""

    def __init__(self):
        self.hist = deque(maxlen=5)
        self.unk = deque(maxlen=5)
        self.last = {}

    def update(self, results):
        self.hist.append({r[2] for r in results if r[2]})
        everyone = set().union(*self.hist)
        confirmed = {n for n in everyone if sum(n in h for h in self.hist) >= 2}
        known, seen = [], set()
        for box, _, name, _ in results:
            if name in confirmed and name not in seen:
                known.append((name, box))
                seen.add(name)
                self.last[name] = box
        ghosts = []
        for n in confirmed - seen:           # recognised person whose face failed for a moment
            if n in self.last:
                known.append((n, self.last[n]))
                ghosts.append(self.last[n])

        def inside(box, g):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            return g[0] <= cx <= g[2] and g[1] <= cy <= g[3]

        unknown = [box for box, _, name, _ in results
                   if name not in confirmed and not any(inside(box, g) for g in ghosts)]
        unknown.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        self.unk.append(len(unknown))
        n = int(round(float(np.median(self.unk))))
        return known, unknown[:n]


def start_enroll(name, app, speaker):
    """Saves the face in front of the camera under `name` (takes ~2.5 seconds)."""
    if not (app.faces and app.faces.ok):
        speaker.say(FACE_OFF_PHRASE, urgent=True)
        return
    speaker.say(FACE_LOOK_PHRASE, urgent=True)

    def work():
        feats, last_id = [], None
        for _ in range(14):
            time.sleep(0.2)
            faces = app.vision.raw_faces
            if faces and id(faces) != last_id:
                last_id = id(faces)
                feats.append(max(faces, key=lambda r: (r[0][2] - r[0][0]) * (r[0][3] - r[0][1]))[1].copy())
        if len(feats) < 4:
            speaker.say(FACE_FAIL_PHRASE, urgent=True)
            return
        old, _ = app.faces.identify(feats[0])
        if old and old.startswith(AUTO_NAME) and old != name:
            app.faces.rename(old, name)       # naming a 'familiar person'
        app.faces.add(name, feats[:8])
        speaker.say(f"تم حفظ {name}", urgent=True)

    threading.Thread(target=work, daemon=True).start()


def money_label(name, conf):
    value = money_value(name)
    coin = is_coin(name) or name.startswith("half")
    return f"{value:g} EGP{' COIN' if coin else ''}  {conf * 100:.0f}%"


def empty_world():
    return dict(rejected=[], seq=0, money={}, potholes=[], people=[], vehicles=[], obstacles=[],
                light=None, dark=False, draw=[], known=[], strangers=[], faces_on=False,
                mode="indoor", width=1280, money_unsure=False)


def build_world(custom_d, coco_d, frame, seq, known=(), unknown=(), faces_on=False, mode="indoor",
                rejected=()):
    """Turns raw detections into a scene: what, where (left/ahead/right) and how big (close)."""
    h, w = frame.shape[:2]
    area = float(h * w)
    world = empty_world()
    world["seq"], world["faces_on"], world["mode"], world["width"] = seq, faces_on, mode, w
    allowed_obstacles = PROFILES[mode]["obstacles"]
    world["rejected"] = list(rejected)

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
                world["draw"].append((money_label(name, conf), box, "money"))
                if conf < 0.8:
                    world["money_unsure"] = True

    for name, items in coco_d.items():
        for conf, box in items:
            f, s = info(box)
            world["draw"].append((name.title(), box, "coco"))
            if name == "person":
                world["people"].append((f, s, box))
            elif name in VEHICLES:
                world["vehicles"].append((name, f, s, box))
            elif name in allowed_obstacles and f >= OBSTACLE_MIN_FRAC:
                world["obstacles"].append((name, f, s, box))
            elif name == "traffic light" and world["light"] is None:
                world["light"] = light_color(frame, box)

    centres = []
    for name, box in known:
        _, s = info(box)
        world["known"].append((name, s, box))
        world["draw"].append((name, box, "known"))
        centres.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    for box in unknown:
        world["draw"].append(("Unknown", box, "unknown"))

    if faces_on:                     # a stranger = an unknown FACE (people without a visible face are ignored)
        for box in unknown:
            f, s = info(box)
            world["strangers"].append((f, s, box))
        if mode == "outdoor":
            world["strangers"] = [x for x in world["strangers"] if x[0] >= 0.004]
    else:
        world["strangers"] = list(world["people"])
        if mode == "outdoor":
            world["strangers"] = [x for x in world["strangers"] if x[0] >= 0.05]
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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"[CAMERA] {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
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
    """Runs the models on the newest frame in the background, so the video never freezes."""

    def __init__(self, camera, custom, coco, faces):
        super().__init__(daemon=True)
        self.camera, self.custom, self.coco, self.faces = camera, custom, coco, faces
        self.money_stab, self.coco_stab = Stabilizer(), Stabilizer()
        self.tracker = FaceTracker()
        self.scene = Scene()
        self.diag = ""
        self.raw_faces = []
        self.world = empty_world()
        self.fps = 0.0
        self.running = True
        self.seq = 0

    def run(self):
        import traceback
        last_n, t_prev = -1, time.time()
        while self.running:
            frame, n = self.camera.read()
            if frame is None or n == last_n:
                time.sleep(0.005)
                continue
            last_n = n
            try:
                mode = getattr(self.scene, "mode", None)
                profile = PROFILES.get(mode) if isinstance(PROFILES, dict) else None
                if not isinstance(profile, dict):
                    profile = next(iter(PROFILES.values()), {}) if isinstance(PROFILES, dict) and PROFILES else {}

                coco_d = self.coco_stab.update(detect_coco(self.coco, frame, profile))
                self.scene.update(frame, coco_d)

                need_val = profile.get("need", 4)
                if not isinstance(need_val, (int, float)):
                    need_val = 4
                if getattr(self, "money_stab", None) is not None:
                    self.money_stab.need = max(int(need_val), 4)

                custom_raw, rejected, self.diag = detect_custom(self.custom, frame, profile)
                custom_d = self.money_stab.update(custom_raw) if getattr(self, "money_stab", None) is not None else custom_raw

                faces_on = bool(self.faces and getattr(self.faces, "ok", False))
                raw = self.faces.analyse(frame) if faces_on else []
                self.raw_faces = raw
                known, unknown = self.tracker.update(raw)
                if faces_on:
                    self.faces.observe([r[1] for r in raw if len(r) > 2 and r[2] is None], time.time())

                self.seq += 1
                self.world = build_world(
                    custom_d, coco_d, frame, self.seq, known, unknown, faces_on,
                    mode, rejected
                )
            except Exception as e:
                traceback.print_exc()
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
        self.known_seen = {}
        self.str_count, self.str_since, self.str_seen, self.str_peak = 0, time.time(), 0.0, 0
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
                say(f"انتبه، توجد حفرة {SIDE_PHRASE[s]}", urgent=True)

        if w["seq"] != self.last_seq:
            self.last_seq = w["seq"]
            biggest = max((v[1] for v in w["vehicles"]), default=0.0)
            self.veh_hist.append((now, biggest))
            while self.veh_hist and now - self.veh_hist[0][0] > 1.5:
                self.veh_hist.popleft()
        near = [v for v in w["vehicles"] if v[1] >= 0.08 or (v[2] == "center" and v[1] >= 0.05)]
        if near:
            name, f, s, _ = max(near, key=lambda v: v[1])
            t0, old = self.veh_hist[0] if self.veh_hist else (now, 0.0)
            if f >= 0.08 and old > 0 and f >= 1.4 * old and now - t0 >= 0.8 \
                    and self.gap("veh_approach", 4, now):
                say(f"انتبه، {AR_NAMES[name]} تقترب منك بسرعة", urgent=True)
            elif self.gap(f"veh_{name}_{s}", 10, now):
                say(f"انتبه، يوجد {AR_NAMES[name]} {SIDE_PHRASE[s]}", urgent=True)

        for name, f, s, _ in sorted(w["obstacles"], key=lambda o: -o[1])[:1]:
            if self.gap(f"obs_{name}_{s}", 10, now):
                say(f"يوجد {AR_NAMES[name]} {SIDE_PHRASE[s]}")

        advice = lane_advice(w)
        if advice and self.gap("lane", 7, now):
            say(f"انتبه، الطريق مشغول أمامك. {advice}", urgent=True)

        # People: quiet. A name is said only when that person (re)appears after 25 s away;
        # "unknown" only when MORE strangers show up than before - never repeated for someone
        # who simply sits next to you.
        fresh = []
        for name, side, _ in w["known"]:
            if now - self.known_seen.get(name, -1e9) > 25:
                fresh.append((name, side, None))
            self.known_seen[name] = now
        if fresh:
            say(known_phrase(fresh))
        count = len(w["strangers"])
        if count != self.str_count:
            self.str_count, self.str_since = count, now
        if count > 0:
            self.str_seen = now
            if count > self.str_peak and now - self.str_since > 2.0:
                say(strangers_phrase(w["strangers"], w["faces_on"]))
                self.str_peak = count
        elif now - self.str_seen > 15:
            self.str_peak = 0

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
            say(money_announcement(w["money"], w["money_unsure"]))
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
    out = [READY_PHRASE, WAIT_PHRASE, UNKNOWN_PHRASE, NO_POTHOLE_PHRASE, NO_VEHICLE_PHRASE,
           NO_PEOPLE_PHRASE, NO_LIGHT_PHRASE, EMPTY_WALLET_PHRASE, CLEARED_PHRASE,
           NO_MONEY_PHRASE, NOTHING_PHRASE, DARK_PHRASE, CLEAR_PATH_PHRASE, HELP_PHRASE,
           ASK_NAME_PHRASE, FACE_LOOK_PHRASE, FACE_FAIL_PHRASE]
    out += [f"انتبه، توجد حفرة {sp}" for sp in SIDE_PHRASE.values()]
    out += [f"انتبه، يوجد {AR_NAMES[v]} {sp}" for v in VEHICLES for sp in SIDE_PHRASE.values()]
    out += [f"انتبه، {AR_NAMES[v]} تقترب منك بسرعة" for v in VEHICLES]
    out += [f"شخص غير معروف {sp}" for sp in SIDE_PHRASE.values()]
    out += [light_phrase(c) for c in ("red", "yellow", "green")]
    out += [f"يوجد {AR_NAMES[o]} {sp}" for o in OBSTACLES for sp in SIDE_PHRASE.values()]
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
            speaker.say(f"تمت إضافة {' و'.join(items_phrases(items))}. {wallet_announcement(wallet.items)}",
                        urgent=True)
        else:
            wallet.remove(items)
            speaker.say(f"تمت إزالة {' و'.join(items_phrases(items))}. {wallet_announcement(wallet.items)}",
                        urgent=True)
    speaker.say(WAIT_PHRASE, urgent=True)
    threading.Thread(target=work, daemon=True).start()


def run_intent(intent, text, state, wallet, brain, frame, speaker, app):
    """Executes a spoken command. Returns the Arabic reply to speak (or None)."""
    if intent == "stop":
        speaker.stop()
        return None
    if intent in ("scene_outdoor", "scene_indoor", "scene_auto"):
        app.scene.manual = {"scene_outdoor": "outdoor", "scene_indoor": "indoor", "scene_auto": None}[intent]
        return {"scene_outdoor": "تم تفعيل وضع الخارج، سأكون أكثر حذراً في قراءة النقود",
                "scene_indoor": "تم تفعيل وضع الداخل",
                "scene_auto": "تم تفعيل الوضع التلقائي"}[intent]
    if intent == "false_alarm":
        save_negative(frame)
        app.neg_count += 1
        return "تم تسجيل هذه الصورة كخطأ، وسأتعلم منها عند التدريب القادم"
    if intent == "harvest_on":
        app.harvest = True
        return "بدأت جمع صور الخلفيات. تأكد ألا توجد نقود أمام الكاميرا"
    if intent == "harvest_off":
        app.harvest = False
        return f"توقفت عن جمع الخلفيات، تم حفظ {app.neg_count} صورة"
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
    if intent == "face_enroll":
        if not (app.faces and app.faces.ok):
            return FACE_OFF_PHRASE
        name = extract_name(text)
        if not name:
            app.pending["enroll"] = True
            return ASK_NAME_PHRASE
        start_enroll(name, app, speaker)
        return None
    if intent == "face_forget":
        if not (app.faces and app.faces.ok):
            return FACE_OFF_PHRASE
        name = extract_name(text, FORGET_MARKERS, last=True)
        if not name:
            return "ما اسم الشخص الذي تريد حذفه؟"
        hit = app.faces.remove(name)
        return f"تم حذف {hit}" if hit else "لا أعرف شخصاً بهذا الاسم"
    if intent == "wallet_clear":
        wallet.clear()
        return CLEARED_PHRASE
    if intent == "wallet_query":
        return wallet_announcement(wallet.items)
    if intent == "wallet_set":
        amt = parse_amount(text)
        if not amt:
            return "قل لي كم يوجد في الجيب"
        wallet.clear()
        wallet.add_amount(amt)
        return f"حسناً، أصبح في الجيب {total_phrase(wallet.total())}"
    if intent == "wallet_add":
        amt = parse_amount(text)
        if amt:
            amt = round(amt * 4) / 4
            wallet.add_amount(amt)
            return f"تمت إضافة {total_phrase(amt)}. معك الآن {total_phrase(wallet.total())}"
        _camera_job("add", state, wallet, speaker)
        return None
    if intent == "wallet_remove":
        amt = parse_amount(text)
        if amt:
            amt = round(amt * 4) / 4
            res = wallet.pay(amt)
            if res is None:
                return f"لا يكفي ما معك، في الجيب {total_phrase(wallet.total())} فقط"
            change = items_total(res[1])
            extra = f" وعاد إليك {total_phrase(change)} فكة." if change else ""
            return f"تم إنفاق {total_phrase(amt)}.{extra} بقي معك {total_phrase(wallet.total())}"
        _camera_job("remove", state, wallet, speaker)
        return None
    if intent == "wallet_undo":
        if not wallet.undo():
            return "لا توجد عمليات للتراجع عنها"
        return f"تم التراجع عن آخر عملية. معك الآن {total_phrase(wallet.total())}"
    if intent == "wallet_history":
        ph = wallet.history_phrases()
        return "آخر العمليات: " + "، ".join(ph) if ph else "لا توجد عمليات بعد"
    if intent == "spent":
        sp = wallet.spent_today()
        return f"أنفقت اليوم {total_phrase(sp)}" if sp > 0 else "لم تنفق شيئاً اليوم"
    if intent == "timer":
        sec = parse_duration(text)
        if not sec:
            return "قل لي بعد كم من الوقت أذكّرك"
        app.reminders.append((time.time() + sec, sec))
        return f"حسناً، سأذكّرك بعد {dur_phrase(sec)}"
    if intent == "timer_cancel":
        n = len(app.reminders)
        app.reminders.clear()
        return "تم إلغاء المنبه" if n else "لا يوجد منبه فعّال"
    if intent == "look_money":
        _camera_job("look", state, wallet, speaker)
        return None
    if intent == "pothole":
        if not state["potholes"]:
            return NO_POTHOLE_PHRASE
        f, s, _ = max(state["potholes"])
        return f"توجد حفرة {SIDE_PHRASE[s]}"
    if intent == "people":
        return who_phrase(state)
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
# ======================= EGP v7 overrides (added by apply_fixes.py) =========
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



WIN = "Smart Visual Assistant"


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

    faces = FaceEngine()
    threading.Thread(target=faces.setup, daemon=True).start()

    vision = Vision(camera, custom, coco, faces)
    vision.start()
    alerts = Alerts(speaker)
    app = types.SimpleNamespace(faces=faces, vision=vision, pending={}, reminders=[],
                            scene=vision.scene, harvest=False, neg_count=0)

    t0 = time.time()
    while camera.read()[0] is None:
        if camera.failed or time.time() - t0 > 8:
            sys.exit("Error: Could not read camera frame")
        time.sleep(0.05)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    ui = Ui()
    fullscreen, debug = False, False
    last_heard, last_diag, last_diag_t = ("", 0.0), "", 0.0
    speaker.say(READY_PHRASE)
    last_n, fps, t_prev, last_cmd = -1, 0.0, time.time(), "-"
    last_mode, last_mode_say, last_harvest = vision.scene.mode, 0.0, 0.0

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

        world = vision.world
        state = dict(world, wallet_total=wallet.total())
        state["context"] = english_context(world, wallet.total())
        state["deep_scan"] = lambda f=frame: deep_scan(custom, f)

        # ---- spoken commands ----
        while not cmd_q.empty():
            alts = cmd_q.get()
            text = alts[0]
            last_heard = (text, time.time())
            if app.pending.get("enroll"):
                app.pending.clear()
                if interpret(text) != "stop":
                    start_enroll(extract_name(text) or text.strip(), app, speaker)
                continue
            intent = next((i for i in map(interpret, alts) if i), None)
            if intent is None:
                n_words = len(text.split())
                if brain.available() and n_words >= 3:
                    intent = "ask_ai"
                elif n_words >= 2:
                    speaker.say(UNKNOWN_PHRASE, urgent=True)
            last_cmd = intent or "unknown"
            reply = run_intent(intent, text, state, wallet, brain, frame, speaker, app)
            if reply:
                speaker.say(reply, urgent=True)

        now = time.time()
        alerts.update(world, now)
        while faces.events:
            faces.events.pop(0)
            speaker.say("أصبحت أتعرف على هذا الشخص")
        if now - last_diag_t > 3:
            if vision.diag and vision.diag != last_diag:
                print(f"[MONEY] {vision.diag}")
                last_diag = vision.diag
            last_diag_t = now
        for r in [r for r in app.reminders if r[0] <= now]:
            app.reminders.remove(r)
            speaker.say(f"رنّ المنبه، مرّ {dur_phrase(r[1])}", urgent=True)

        if vision.scene.mode != last_mode:
            last_mode = vision.scene.mode
            if now - last_mode_say > 20:
                last_mode_say = now
                speaker.say("يبدو أنك الآن في الخارج، سأكون أكثر حذراً" if last_mode == "outdoor"
                            else "يبدو أنك الآن في الداخل")
        if app.harvest and now - last_harvest >= 2 and not world["money"]:
            save_negative(frame, "harv")
            app.neg_count += 1
            last_harvest = now

        # ---- draw ----
        dt = now - t_prev
        t_prev = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps
        mic = ("OFF" if not (listener.ok and listener.enabled)
               else "SPEAKING" if speaker.busy() else "LISTENING")
        pills = [(vision.scene.mode.title() + (" Auto" if vision.scene.manual is None else ""), (215, 155, 70))]
        if app.harvest:
            pills.append((f"Collecting {app.neg_count}", (225, 75, 75)))
        elif app.neg_count:
            pills.append((f"Mistakes {app.neg_count}", (225, 130, 75)))
        output = ui.render(frame, dict(
            world=world, pocket=wallet.total(), mic=mic, level=listener.level, thr=listener.threshold,
            voice_on=speaker.enabled, pills=pills, debug=debug, intent=last_cmd,
            caption=brain.text if (brain.text and now - brain.stamp < 12) else "",
            heard=last_heard[0] if now - last_heard[1] < 6 else ""))
        cv2.imshow(WIN, output)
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
        elif key == ord("b"):
            debug = not debug
        elif key == ord("o"):
            vision.scene.manual = {None: "outdoor", "outdoor": "indoor", "indoor": None}[vision.scene.manual]
        elif key == ord("n"):
            save_negative(frame)
            app.neg_count += 1
            speaker.say("تم تسجيل هذه الصورة كخطأ", urgent=True)
        elif key == ord("h"):
            app.harvest = not app.harvest
        elif key == ord("w"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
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


