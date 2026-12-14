"""Paths, saved settings and the Settings window (Tkinter). UI text is English only."""
import json
import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)          # True when running as the installed .exe
APP_DIR = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent
DATA_DIR = (Path(os.environ.get("APPDATA", str(Path.home()))) / "SmartAssistant"
            if FROZEN else APP_DIR)
DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = DATA_DIR / "settings.json"

VOICES = {"Female - Standard Arabic (Zariyah)": "ar-SA-ZariyahNeural",
          "Male - Standard Arabic (Hamed)": "ar-SA-HamedNeural",
          "Female - Egyptian (Salma)": "ar-EG-SalmaNeural",
          "Male - Egyptian (Shakir)": "ar-EG-ShakirNeural"}
DEFAULTS = {"camera_index": 0, "mic_device": None, "voice": "ar-SA-ZariyahNeural",
            "mirror": True, "allow_interrupt": False, "api_key": ""}


def load_settings():
    data = dict(DEFAULTS)
    try:
        data.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass
    return data


def save_settings(data):
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _probe_cameras(limit=4):
    import cv2
    found = []
    for i in range(limit):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found


def _list_mics():
    try:
        import sounddevice as sd
        return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0]
    except Exception:
        return []


def run_gui():
    """Opens the settings window. Returns True if the user pressed Save."""
    import tkinter as tk
    from tkinter import ttk

    cur = load_settings()
    root = tk.Tk()
    root.title("Smart Visual Assistant - Settings")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=14)
    frm.grid()

    cams = _probe_cameras() or [0]
    mics = _list_mics()
    cam_values = [f"Camera {i}" for i in cams]
    mic_values = ["Windows default"] + [f"{i}: {n}" for i, n in mics]
    voice_names = list(VOICES)

    cam_var = tk.StringVar(value=f"Camera {cur['camera_index']}"
                           if cur["camera_index"] in cams else cam_values[0])
    mic_var = tk.StringVar(value=next((m for m in mic_values if cur["mic_device"] is not None
                                       and m.startswith(f"{cur['mic_device']}:")), mic_values[0]))
    voice_var = tk.StringVar(value=next((n for n, v in VOICES.items() if v == cur["voice"]),
                                        voice_names[0]))
    mirror_var = tk.BooleanVar(value=bool(cur["mirror"]))
    intr_var = tk.BooleanVar(value=bool(cur["allow_interrupt"]))
    key_var = tk.StringVar(value=cur["api_key"])

    rows = (("Camera", ttk.Combobox(frm, textvariable=cam_var, values=cam_values,
                                    state="readonly", width=42)),
            ("Microphone", ttk.Combobox(frm, textvariable=mic_var, values=mic_values,
                                        state="readonly", width=42)),
            ("Voice", ttk.Combobox(frm, textvariable=voice_var, values=voice_names,
                                   state="readonly", width=42)),
            ("Anthropic API key (optional)", ttk.Entry(frm, textvariable=key_var,
                                                       show="*", width=45)))
    for r, (label, widget) in enumerate(rows):
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=6, padx=(0, 12))
        widget.grid(row=r, column=1, pady=6)
    ttk.Checkbutton(frm, text="Fix mirrored camera picture", variable=mirror_var).grid(
        row=4, column=1, sticky="w")
    ttk.Checkbutton(frm, text="Allow interrupting while it speaks (use headphones)",
                    variable=intr_var).grid(row=5, column=1, sticky="w")

    result = {"saved": False}

    def save():
        mic_sel = mic_var.get()
        save_settings({
            "camera_index": int(cam_var.get().split()[-1]),
            "mic_device": None if mic_sel == "Windows default" else int(mic_sel.split(":")[0]),
            "voice": VOICES[voice_var.get()],
            "mirror": mirror_var.get(),
            "allow_interrupt": intr_var.get(),
            "api_key": key_var.get().strip(),
        })
        result["saved"] = True
        root.destroy()

    def cancel():
        if not SETTINGS_FILE.exists():
            save_settings(dict(DEFAULTS))
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=6, column=1, sticky="e", pady=(14, 0))
    ttk.Button(btns, text="Cancel", command=cancel).grid(row=0, column=0, padx=6)
    ttk.Button(btns, text="Save", command=save).grid(row=0, column=1)
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.mainloop()
    return result["saved"]