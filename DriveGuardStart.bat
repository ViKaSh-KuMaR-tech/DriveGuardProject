@echo off
title DriveGuard
cd /d D:\driveguardproject

echo Starting DriveGuard...
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found!
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py

echo.
echo DriveGuard has stopped.
pause