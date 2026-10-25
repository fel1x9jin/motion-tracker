@echo off
cd /d "%~dp0"
echo Camera + moving object tracking. Press q or Esc in the video window to stop.
python motion_tracker.py 0 %*
pause
