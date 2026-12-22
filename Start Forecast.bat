@echo off
title GB power price forecast
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\venvs\energy-trading\Scripts\python.exe"
if not exist "%PY%" (
  echo Please double-click Setup.bat first.
  pause
  exit /b 1
)
echo Starting the page. Your browser will open in a few seconds.
echo Keep this window open while you use it. Close it to stop.
"%PY%" -m streamlit run app/page.py --server.address localhost
pause
