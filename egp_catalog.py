"""Egyptian money catalog - ONE place that defines every note/coin the assistant knows.

Used by build_dataset.py (training classes) and smart_assistant.py (recognition + speech).

Key idea: for a blind user the AMOUNT matters, not the design. So every visual
variant of a denomination (old paper, new paper, polymer, "new", ...) is a separate
training class but maps to ONE canonical key such as "10_note" / "1_coin" / "0.25_coin".
The wallet, the spoken totals and the stabiliser all work on canonical keys, so a
note that flickers between "10_pound" and "10_pound_new" is still counted once.

To teach the model a new design: add a class name here (any name that starts with the
value, e.g. "50_pound_new2"), re-run build_dataset.py, collect photos with
collect_train.py, and re-run train_pro.py. Nothing else in the code needs to change.

Egyptian money in circulation (checked Dec 2026):
  notes : 25 pt, 50 pt (rare), 1, 5, 10 (paper + polymer), 20 (paper + polymer), 50, 100, 200
  coins : 25 pt, 50 pt, 1 pound, and the 2-pound coin announced in April 2026
"""
import re

# IDs 0..11 are kept EXACTLY as before so older labels / models stay compatible.
# New classes are appended at the end.
CLASS_NAMES = [
    "pothole",            # 0
    "half_pound_coin",    # 1   50 piastres coin
    "1_pound_note",       # 2
    "1_pound_coin",       # 3
    "5_pound",            # 4
    "10_pound",           # 5
    "10_pound_new",       # 6
    "20_pound",           # 7
    "20_pound_new",       # 8
    "50_pound",           # 9
    "100_pound",          # 10
    "200_pound",          # 11
    "25_piastre_coin",    # 12  new
    "25_piastre_note",    # 13  new (rare old paper)
    "50_piastre_note",    # 14  new (rare old paper)
    "2_pound_coin",       # 15  new (introduced 2026)
]

# Folder name in the original Kaggle dataset -> class id (unchanged)
_BASE_FOLDERS = ["0.5 coin", "1", "1 coin", "5", "10", "10 new",
                 "20", "20 new", "50", "100", "200"]
FOLDER_TO_ID = {f.lower(): i + 1 for i, f in enumerate(_BASE_FOLDERS)}
# Optional folders you can create for the new classes (same layout: Train/<folder>/img.jpg)
FOLDER_TO_ID.update({"25 piastre coin": 12, "25 piastre note": 13,
                     "50 piastre note": 14, "2 coin": 15, "2 pound coin": 15})

# Every denomination a complete model should know (canonical keys)
EXPECTED = {"0.25_coin", "0.25_note", "0.5_coin", "0.5_note", "1_coin", "1_note", "2_coin",
            "5_note", "10_note", "20_note", "50_note", "100_note", "200_note"}

_PIASTRE = {"piastre", "piastres", "qirsh", "pt"}
_IGNORE = {"pound", "pounds", "egp", "le"}

DENOM_AR = {0.25: "خمسة وعشرين قرشاً", 0.5: "خمسين قرشاً", 1: "جنيه واحد", 2: "جنيهين",
            5: "خمسة جنيهات", 10: "عشرة جنيهات", 20: "عشرين جنيهاً", 50: "خمسين جنيهاً",
            100: "مئة جنيه", 200: "مئتي جنيه"}


def parse_money(name):
    """'10_pound_new' -> (10.0, 'note', 'new'); '25_piastre_coin' -> (0.25, 'coin', '');
    'half_pound_coin' -> (0.5, 'coin', ''); 'pothole' or anything else -> None."""
    n = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    toks = [t for t in n.split("_") if t]
    if not toks:
        return None
    value, kind, piastre, variant = None, None, False, []
    for t in toks:
        if value is None:
            if t == "half":
                value = 0.5
                continue
            if t == "quarter":
                value = 0.25
                continue
            try:
                value = float(t)
                continue
            except ValueError:
                return None            # the name must START with the value
        if t in _PIASTRE:
            piastre = True
        elif t == "coin":
            kind = "coin"
        elif t in ("note", "paper"):
            kind = "note"
        elif t not in _IGNORE:
            variant.append(t)
    if value is None or value <= 0:
        return None
    if piastre:
        value /= 100.0
    if kind is None:
        kind = "coin" if value < 1 else "note"
    return value, kind, " ".join(variant)


def canon_key(name):
    p = parse_money(name)
    return f"{p[0]:g}_{p[1]}" if p else None


def money_value(name):
    p = parse_money(name)
    return p[0] if p else None


def is_coin(name):
    p = parse_money(name)
    return bool(p and p[1] == "coin")


def missing_denominations(model_names):
    """Denominations that the trained model has no class for (so it can never see them)."""
    have = {canon_key(n) for n in model_names}
    return sorted(EXPECTED - have)


if __name__ == "__main__":
    for n in CLASS_NAMES + ["10", "200", "0.5_coin", "1_coin", "50_piastre_coin", "20_new"]:
        print(f"{n:<18} -> {canon_key(n)}")
    print("missing for old 12-class model:", missing_denominations(CLASS_NAMES[:12]))
