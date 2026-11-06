@echo off
cd /d "%~dp0"
echo 网球单打打法画像。只在本机打开，不会上传视频。
echo 关掉弹出的黑窗口就会停止。
if exist "G:\motion-tracker-venv\Scripts\python.exe" (
  "G:\motion-tracker-venv\Scripts\python.exe" -m tennis_style
) else (
  python -m tennis_style
)
pause
