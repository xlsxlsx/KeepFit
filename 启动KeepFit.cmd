@echo off
set ELECTRON_RUN_AS_NODE=
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" set "KEEPFIT_PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "release\KeepFit-0.3.0\win-unpacked\KeepFit.exe" (
  start "" "release\KeepFit-0.3.0\win-unpacked\KeepFit.exe"
) else if exist "release\KeepFit-0.2.0\win-unpacked\KeepFit.exe" (
  start "" "release\KeepFit-0.2.0\win-unpacked\KeepFit.exe"
) else if exist "release\KeepFit-0.1.0-Windows.exe" (
  start "" "release\KeepFit-0.1.0-Windows.exe"
) else if exist "release\win-unpacked\KeepFit.exe" (
  start "" "release\win-unpacked\KeepFit.exe"
) else (
  call npm start
  if errorlevel 1 pause
)
