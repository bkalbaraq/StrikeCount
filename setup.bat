@echo off
setlocal EnableDelayedExpansion
REM StrikeCount: set up the project on a new Windows computer.
REM Creates the Python environment, installs everything, optionally adds
REM Google's adb (for the phone over USB), then runs the tests.
REM Everything is also written to data\setup\setup_log.txt, to diagnose problems afterwards.
cd /d "%~dp0"
if not exist data\setup mkdir data\setup
set LOG=data\setup\setup_log.txt
REM Python output goes into the log file; keep symbols like the arrow from crashing it.
set PYTHONIOENCODING=utf-8
echo === StrikeCount setup %date% %time% on %COMPUTERNAME% === > %LOG%

echo.
echo ============================================================
echo   StrikeCount setup
echo ============================================================
echo.

REM ---- 1. Python 3.12 -------------------------------------------------------
py -3.12 --version >> %LOG% 2>&1
if errorlevel 1 (
  echo Python 3.12 is not installed on this computer.
  echo Python 3.12 is not installed.>> %LOG%
  choice /m "Install Python 3.12 now (with winget, from the official Python package)"
  if errorlevel 2 (
    echo Install Python 3.12 from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then run this file again.
    pause
    exit /b 1
  )
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  echo.
  echo Python is installed. CLOSE this window and double-click setup.bat again.
  pause
  exit /b 0
)
echo [1/5] Python 3.12 found.

REM ---- 2. Virtual environment ----------------------------------------------
if not exist .venv\Scripts\python.exe (
  echo [2/5] Creating the Python environment (.venv^)...
  py -3.12 -m venv .venv >> %LOG% 2>&1
  if errorlevel 1 (
    echo Could not create .venv. See %LOG%
    pause
    exit /b 1
  )
) else (
  echo [2/5] Python environment already exists.
)

REM ---- 3. Packages -----------------------------------------------------------
echo [3/5] Installing packages. This can take a few minutes the first time...
.venv\Scripts\python.exe -m pip install --upgrade pip >> %LOG% 2>&1
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt >> %LOG% 2>&1
if errorlevel 1 (
  echo Package installation failed. The details are in %LOG%
  pause
  exit /b 1
)
REM The project itself (src\strikecount), so "python -m strikecount" works.
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e . >> %LOG% 2>&1
if errorlevel 1 (
  echo Installing StrikeCount itself failed. The details are in %LOG%
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import onnxruntime as o; print('ONNX Runtime', o.__version__, o.get_available_providers())" >> %LOG% 2>&1
echo       Packages installed.

REM ---- 4. adb for the phone over USB (optional) ----------------------------
if exist tools\platform-tools\adb.exe (
  echo [4/5] adb already present.
) else (
  echo.
  echo [4/5] adb lets the laptop get the phone's video over the USB cable
  echo       ^(no Wi-Fi needed, less delay^). It is Google's official Android tool, about 7 MB.
  choice /m "Download adb from dl.google.com into tools\platform-tools"
  if errorlevel 2 (
    echo       Skipped. The phone will connect over Wi-Fi or its hotspot instead.
    echo adb skipped.>> %LOG%
  ) else (
    if not exist tools mkdir tools
    curl -L -o tools\platform-tools.zip https://dl.google.com/android/repository/platform-tools-latest-windows.zip >> %LOG% 2>&1
    tar -xf tools\platform-tools.zip -C tools >> %LOG% 2>&1
    del tools\platform-tools.zip
    if exist tools\platform-tools\adb.exe (
      echo       adb installed.
      tools\platform-tools\adb.exe version >> %LOG% 2>&1
    ) else (
      echo       adb download failed. See %LOG%. Wi-Fi still works.
    )
  )
)

REM ---- 5. Checks ---------------------------------------------------------------
echo [5/5] Running the tests (about a minute)...
echo. >> %LOG%
echo ---- pytest ---- >> %LOG%
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -rN >> %LOG% 2>&1
if errorlevel 1 (
  echo       Some tests FAILED. The details are in %LOG%
) else (
  echo       All tests passed.
)
echo.
choice /m "Also measure how fast the pose models run on this laptop (takes a few minutes)"
if errorlevel 2 goto done
echo ---- benchmark ---- >> %LOG%
.venv\Scripts\python.exe scripts\benchmark.py >> %LOG% 2>&1
echo       Benchmark done.

:done
echo.
echo ============================================================
echo   Setup finished. Start the app with start_phone_direct.bat
echo   Setup log: %CD%\%LOG%
echo ============================================================
pause
