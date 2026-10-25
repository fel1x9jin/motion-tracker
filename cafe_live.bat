@echo off
cd /d "%~dp0"
echo Cafe monitor - camera 0. Press q or Esc in the video window to stop.
echo Report updates every minute: output\cafe_camera\report.html
python cafe_monitor.py run 0 --zones zones.json %*
pause
