"""Microphone diagnostic. Run:  py mic_test.py

Checks, step by step: libraries -> microphone devices -> recording level ->
Arabic (Egypt) speech recognition. Tells you exactly which step fails.
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

print(f"Python {sys.version.split()[0]}\n")

print("1) Libraries")
missing = []
for mod in ("numpy", "sounddevice"):
    try:
        __import__(mod)
        print(f"   OK       {mod}")
    except Exception as e:
        print(f"   MISSING  {mod}  ({e})")
        missing.append(mod)
try:
    import speech_recognition  # noqa: F401
    print("   OK       speech_recognition")
except Exception as e:
    print(f"   skipped  speech_recognition ({e}) - built-in fallback will be used")
if missing:
    sys.exit("\nFix: py -m pip install " + " ".join(missing))

import numpy as np
import sounddevice as sd

print("\n2) Input devices (number, name)")
default_in = sd.default.device[0]
found = False
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] > 0:
        found = True
        mark = "  <-- default" if i == default_in else ""
        print(f"   [{i}] {d['name']}{mark}")
if not found:
    sys.exit("\nNo microphone found. Plug one in / enable it in Windows Sound settings.")

from smart_assistant import MIC_DEVICE, google_stt  # noqa: E402

if len(sys.argv) > 1:          # py mic_test.py 16
    MIC_DEVICE = int(sys.argv[1])

print(f"\n3) Recording 5 seconds from device {MIC_DEVICE if MIC_DEVICE is not None else 'default'}"
      " - SPEAK NOW in Arabic (for example: ازيك يا مساعد)")
info = sd.query_devices(MIC_DEVICE, "input")
rate = int(info["default_samplerate"])
try:
    rec = sd.rec(int(5 * rate), samplerate=rate, channels=1, dtype="int16", device=MIC_DEVICE)
    sd.wait()
except Exception as e:
    sys.exit(f"\nCannot record: {e}\n"
             "Fix: Windows Settings > Privacy & security > Microphone > allow apps/desktop apps.")

audio = rec.reshape(-1).astype(np.float32)
peak = float(np.max(np.abs(audio)))
rms = float(np.sqrt(np.mean(audio ** 2)))
print(f"   peak level: {peak:.0f}   average: {rms:.0f}   (speech is usually peak > 2000)")
if peak < 300:
    sys.exit("\nThe microphone is recording silence.\n"
             "Fix: Windows Sound settings > Input > pick the right mic and raise its volume, "
             "or set MIC_DEVICE in smart_assistant.py to another number from the list above.")

print("\n4) Arabic recognition (needs internet)")
if rate != 16000:
    n = int(len(audio) * 16000 / rate)
    audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
try:
    text = google_stt(audio.astype(np.int16).tobytes())
    if text:
        print(f"   HEARD: {text}")
        print("\nAll good. The mic works; run: py smart_assistant.py")
    else:
        print("   Nothing understood. Speak louder/closer and try again.")
except Exception as e:
    print(f"   FAILED: {e}\n   Check your internet connection / firewall.")