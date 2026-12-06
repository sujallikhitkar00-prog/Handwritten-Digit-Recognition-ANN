@echo off
title DigitRecognizer - ANN Project
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3.11 -m venv venv
  if errorlevel 1 py -3.10 -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python launch.py
pause
