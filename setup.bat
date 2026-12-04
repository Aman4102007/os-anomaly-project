@echo off
cd /d "%~dp0"
py -3 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
.venv\Scripts\python.exe train.py || goto fail
echo Setup complete. Run dashboard.bat.
pause
exit /b 0
:fail
echo Setup failed. Check the error above.
pause
exit /b 1
