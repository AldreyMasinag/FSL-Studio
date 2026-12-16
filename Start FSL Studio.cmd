@echo off
setlocal
cd /d "%~dp0"
title FSL Studio 5
echo Opening FSL Studio in your browser. Keep this window open while practicing.
python -B app.py
if errorlevel 1 pause
