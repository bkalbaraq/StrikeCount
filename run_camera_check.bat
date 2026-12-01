@echo off
REM Runs the camera test, then the app, and saves everything to data\camera_check\
cd /d "%~dp0"
if not exist data\camera_check mkdir data\camera_check
echo Close OBS and any other app using the camera. Running the camera test (about 30 seconds)...
.venv\Scripts\python.exe scripts\camera_check.py --camera 0 > data\camera_check\check_log.txt 2>&1
type data\camera_check\check_log.txt
echo.
echo Now starting StrikeCount. Watch it for about 20 seconds, then close its window.
.venv\Scripts\python.exe -m strikecount --camera 0 --log-level DEBUG > data\camera_check\app_log.txt 2>&1
echo.
echo Done. The logs are in data\camera_check\
pause
