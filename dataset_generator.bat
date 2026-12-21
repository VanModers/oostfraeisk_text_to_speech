@echo off
cd /d "%~dp0"
python src\dataset_generator.py
echo.
pause
