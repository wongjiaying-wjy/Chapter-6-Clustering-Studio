@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Install Python 3.12 from python.org and try again.
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -c "import streamlit,plotly,sklearn,pdfplumber,wordcloud" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe run.py
pause
