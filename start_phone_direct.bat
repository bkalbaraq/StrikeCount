@echo off
setlocal EnableDelayedExpansion
REM StrikeCount: start the app with the video straight from the DroidCam phone app.
REM (The DroidCam PC client and its virtual camera are NOT needed.)
REM Uses the USB cable when adb is available, otherwise Wi-Fi / the phone's hotspot.
cd /d "%~dp0"
if not exist data\camera_check mkdir data\camera_check
set LOG=data\camera_check\phone_log.txt
set PYTHONIOENCODING=utf-8
echo === %date% %time% on %COMPUTERNAME% === > %LOG%

if not exist .venv\Scripts\python.exe (
  echo.
  echo The Python environment ^(.venv^) is missing, so StrikeCount can't start yet.
  echo Run setup.bat first ^(once per computer^), then run this file again.
  echo .venv missing - setup.bat not run.>> %LOG%
  pause
  exit /b 1
)

echo.
echo Before continuing:
echo   1) If the DroidCam PC client is open, close it (File, then Exit).
echo      The phone app can only send video to one program at a time.
echo   2) Open the DroidCam app on the PHONE and leave it on its main screen
echo      (it shows "WiFi IP" and "Port 4747"). Keep the phone screen on.
echo   3) USB: plug the phone in (USB debugging must be on).
echo      No cable? Connect the laptop to the phone's hotspot (or the same Wi-Fi).
echo.
pause

REM ---- Try USB (adb) first -----------------------------------------------------
set ADB=
for %%P in ("%~dp0tools\platform-tools\adb.exe" "%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" "G:\client\bin\64bit\adb.exe") do if exist %%P if not defined ADB set ADB=%%~P
if not defined ADB for /f "delims=" %%A in ('where adb 2^>nul') do if not defined ADB set ADB=%%A

set URL=
if defined ADB (
  echo Found adb: !ADB!>> %LOG%
  "!ADB!" start-server >> %LOG% 2>&1
  set STATE=
  for /f "skip=1 tokens=2" %%S in ('"!ADB!" devices') do set STATE=%%S
  "!ADB!" devices >> %LOG% 2>&1
  if "!STATE!"=="device" (
    "!ADB!" forward tcp:4747 tcp:4747 >> %LOG% 2>&1
    set URL=http://127.0.0.1:4747/video
    echo Connected over USB.
  ) else if "!STATE!"=="unauthorized" (
    echo The phone is asking "Allow USB debugging?". Tap ALLOW on the phone, then run this file again.
    echo If you'd rather use Wi-Fi now, continue below.
  ) else (
    echo No phone found over USB. Check the cable and that USB debugging is on.
  )
)

REM ---- Otherwise Wi-Fi / hotspot ---------------------------------------------------
if not defined URL (
  echo.
  echo Using Wi-Fi. The phone and this computer must be on the same network
  echo ^(or this computer connected to the phone's hotspot^).
  set /p IP=Type the "WiFi IP" shown in the DroidCam phone app, then press Enter: 
  set URL=http://!IP!:4747/video
)

echo Using !URL!>> %LOG%
echo Testing the stream (a few seconds)...
.venv\Scripts\python.exe scripts\camera_check.py --source !URL! >> %LOG% 2>&1
type %LOG%
echo.
echo Starting StrikeCount. Close its window when you're finished.
.venv\Scripts\python.exe -m strikecount --source !URL! > data\camera_check\app_log.txt 2>&1
echo.
echo StrikeCount closed. Logs are in data\camera_check\ and data\logs\
pause
