@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: drag a video file onto this .bat, or run: cafe_setup.bat 0
  echo Opening camera 0 ...
  python cafe_monitor.py setup 0
) else (
  python cafe_monitor.py setup "%~1"
)
pause
