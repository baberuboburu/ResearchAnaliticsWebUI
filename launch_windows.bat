@echo off
setlocal
cd /d "%~dp0"

python launcher.py
if errorlevel 1 (
  echo Launcher failed with errorlevel %errorlevel%.
  pause
)
