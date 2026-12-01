@echo off
setlocal
REM StrikeCount: pack the project into ONE zip file to move it to another computer.
REM The zip is created INSIDE this folder, next to this file, and the folder
REM opens with the zip selected when it is done.
REM Leaves out the Python environment (.venv) and caches: the other computer
REM rebuilds those with setup.bat. Recordings in data\ ARE included.
cd /d "%~dp0"
for %%I in ("%~dp0.") do set PROJ=%%~nxI
set ZIP=StrikeCount_laptop.zip
set LOG=%~dp0pack_log.txt
if exist "%ZIP%" del "%ZIP%"
echo Packing the project (about 430 MB, may take a minute or two)...
echo Please wait until it says Done.
cd ..
tar -a -c -f "%PROJ%\%ZIP%" --exclude=%ZIP% --exclude=pack_log.txt --exclude=%PROJ%/.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=.ruff_cache --exclude=%PROJ%/data/camera_check "%PROJ%" > "%LOG%" 2>&1
set ERR=%errorlevel%
cd /d "%~dp0"
if not "%ERR%"=="0" goto failed
if not exist "%ZIP%" goto failed
for %%A in ("%ZIP%") do set SIZE=%%~zA
echo Done: %~dp0%ZIP% (%SIZE% bytes)>> "%LOG%"
echo.
echo Done! The zip is here:
echo    %~dp0%ZIP%
echo A window will open with the zip selected.
echo Copy ONLY that one file to the laptop.
explorer /select,"%~dp0%ZIP%"
pause
exit /b 0

:failed
echo FAILED (error %ERR%)>> "%LOG%"
echo.
echo Something went wrong while packing. The details are in pack_log.txt.
pause
exit /b 1
