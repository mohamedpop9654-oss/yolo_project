from pathlib import Path

labels_dir = Path("AllData/train/labels")

def get_class(filename):
    name = filename.lower()

    # 0 = Pothole
    if "pothole" in name:
        return 0

    # 1 = Half Pound
    if name.startswith("0.5") or name.startswith("0_5"):
        return 1

    # 2 = One Pound Coin (جنيه فضة)
    if "coin" in name and name.startswith("1"):
        return 2

    # 3 = One Pound Paper (جنيه ورق)
    if name.startswith("1_"):
        return 3

    # 4 = Five Pounds
    if name.startswith("5_") or name.startswith("5."):
        return 4

    # 5 = Ten Old
    if "10_old" in name or "10 old" in name:
        return 5

    # 6 = Ten New
    if "10_new" in name or "10 new" in name:
        return 6

    # 7 = Twenty Old
    if "20_old" in name or "20 old" in name:
        return 7

    # 8 = Twenty New
    if "20_new" in name or "20 new" in name:
        return 8

    # 9 = Fifty
    if name.startswith("50_") or name.startswith("50."):
        return 9

    # 10 = One Hundred
    if name.startswith("100_") or name.startswith("100."):
        return 10

    # 11 = Two Hundred
    if name.startswith("200_") or name.startswith("200."):
        return 11

    return None


for file in labels_dir.glob("*.txt"):
    new_class = get_class(file.name)

    if new_class is None:
        print(f"SKIPPED: {file.name}")
        continue

    lines = file.read_text().splitlines()

    new_lines = []

    for line in lines:
        parts = line.split()

        if len(parts) >= 5:
            parts[0] = str(new_class)
            new_lines.append(" ".join(parts))

    file.write_text("\n".join(new_lines))

    print(f"{file.name} -> class {new_class}")

print("\nDONE!")