@echo off
REM Step 2 of 2: makes installer\SmartAssistant_Setup.exe (needs Inno Setup 6.3+ and build_app.bat done).
set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" (
  echo Inno Setup 6 not found. Install it from https://jrsoftware.org/isdl.php
  exit /b 1
)
if not exist dist\SmartAssistant\SmartAssistant.exe (
  echo Run build_app.bat first.
  exit /b 1
)
"%ISCC%" installer.iss
echo.
echo DONE: installer\SmartAssistant_Setup.exe
