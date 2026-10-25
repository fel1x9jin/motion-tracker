@echo off
cd /d "%~dp0"
echo Camera + face tracking. Press q or Esc in the video window to stop.
python motion_tracker.py 0 --detector face %*
pause
