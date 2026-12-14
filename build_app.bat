@echo off
REM Step 1 of 2: builds dist\SmartAssistant\ (the app folder).
REM Run from the YOLO-Project folder (the one that has runs\ and yolov8s.pt).
REM Step 2: run build_installer.bat to make the Setup.exe.

py -m pip install -r requirements.txt
if errorlevel 1 goto :fail

set MODEL=runs\detect\train_pro\weights\best.pt
if not exist "%MODEL%" set MODEL=runs\detect\train_final\weights\best.pt
if not exist "%MODEL%" set MODEL=runs\detect\train_merged-4\weights\best.pt
if not exist "%MODEL%" (
  echo ERROR: no trained model found in runs\detect\
  goto :fail
)
if not exist yolov8s.pt (
  echo ERROR: yolov8s.pt not found in this folder
  goto :fail
)

if exist build rmdir /s /q build
if exist dist\SmartAssistant rmdir /s /q dist\SmartAssistant

py -m PyInstaller --noconfirm --onedir --noconsole --name SmartAssistant ^
  --collect-all ultralytics --collect-all speech_recognition --collect-all sounddevice ^
  --collect-all _sounddevice_data --collect-all edge_tts --collect-all anthropic ^
  --collect-all certifi --hidden-import tkinter --hidden-import arabic_reshaper --hidden-import bidi.algorithm smart_assistant.py
if errorlevel 1 goto :fail

mkdir dist\SmartAssistant\models
copy /y "%MODEL%" dist\SmartAssistant\models\best.pt
copy /y yolov8s.pt dist\SmartAssistant\models\yolov8s.pt
if exist face_models xcopy /e /i /y face_models dist\SmartAssistant\face_models

echo.
echo DONE: dist\SmartAssistant\SmartAssistant.exe
echo Test it, then run build_installer.bat
exit /b 0

:fail
echo.
echo BUILD FAILED
exit /b 1
