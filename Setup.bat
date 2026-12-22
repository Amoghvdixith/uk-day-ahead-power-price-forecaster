@echo off
title Setup - GB power price forecast
cd /d "%~dp0"
set "PY=py -3.14"
%PY% -c "pass" >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info[:2] != (3, 14))" >nul 2>&1
if errorlevel 1 (
  echo Python 3.14 was not found. Install it from https://www.python.org/downloads/
  echo Then double-click Setup.bat again.
  pause
  exit /b 1
)
echo Creating a private Python folder called .venv ...
%PY% -m venv .venv
if errorlevel 1 goto failed
echo Installing the packages. This takes a few minutes ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Setup finished. Now double-click "Start Forecast.bat".
pause
exit /b 0
:failed
echo.
echo Setup did not finish. Check your internet connection and run it again.
pause
exit /b 1
