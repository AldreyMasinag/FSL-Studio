@echo off
setlocal
cd /d "%~dp0"
title FSL Studio 5 - Research
echo Open My model in FSL Studio to follow progress. The camera is not needed.
python -B experiment.py
if errorlevel 1 goto failure
echo Completed. Restart FSL Studio and retrain your personal model to use the update.
pause
exit /b 0
:failure
echo Stopped. Run again to resume from the most recent epoch.
pause
exit /b 1
