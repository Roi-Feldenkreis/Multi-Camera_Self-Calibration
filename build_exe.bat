@echo off
rem Builds dist\CalibGUI\CalibGUI.exe.
rem Run this from the environment made for the GUI (prompt shows "(calibgui)"):
rem     conda activate calibgui
rem     .\build_exe.bat          (PowerShell)   or   build_exe.bat   (cmd)
cd /d "%~dp0"
if not exist GoCal_derefract.py (
    echo This file must sit in the project root, next to GoCal_derefract.py.
    goto :fail
)
python -m pip install --upgrade pyinstaller PySide6-Essentials || goto :fail
echo.
echo Building the exe. This takes a few minutes; the full log goes to build_log.txt
python -m PyInstaller CalibGUI.spec --noconfirm --clean > build_log.txt 2>&1
if errorlevel 1 (
    echo.
    echo ---- last lines of build_log.txt ----
    powershell -NoProfile -Command "Get-Content build_log.txt -Tail 40"
    goto :fail
)
echo.
echo Build finished:  %~dp0dist\CalibGUI\CalibGUI.exe
echo Keep the whole dist\CalibGUI folder together; make a shortcut to the exe if you like.
pause
exit /b 0
:fail
echo.
echo Build FAILED. The full log is in build_log.txt in the project root.
pause
exit /b 1
