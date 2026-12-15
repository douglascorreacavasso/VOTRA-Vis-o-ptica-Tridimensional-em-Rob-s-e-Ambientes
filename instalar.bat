@echo off
cd /d "%~dp0"
py -3 -m venv .venv || exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
echo Instalacao concluida. Execute iniciar.bat.
pause
