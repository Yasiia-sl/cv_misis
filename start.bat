@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe reproduce.py
if errorlevel 1 goto failed
echo Finished. See run\verified\verification.txt
pause
exit /b 0
:failed
echo Check Python 3.12, the installation log and your network connection.
pause
exit /b 1
