@echo off
setlocal
cd /d "%~dp0"

REM ============================================================
REM  OMR Sheet Reader - CustomTkinter GUI
REM  Tabs: Scan | Template Designer | Validation & Conditions
REM ============================================================

set "PY=py -3"

%PY% -c "import cv2, numpy, customtkinter, PIL" 2>nul
if errorlevel 1 (
    echo [ERROR] Missing dependencies. Install with:
    echo    %PY% -m pip install opencv-python numpy customtkinter pillow pyzbar
    echo.
    pause
    exit /b 1
)

echo Starting OMR Sheet Reader GUI...
%PY% "%~dp0omr_gui.py" %*
if errorlevel 1 (
    echo.
    echo [ERROR] GUI exited with an error.
    pause
    exit /b 1
)

endlocal
