@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYGAME_HIDE_SUPPORT_PROMPT=1"
set "PYTHONPATH=%CD%\.venv\packages"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto ready
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%PY%" goto ready
set "PY=python"
where python >nul 2>nul
if not errorlevel 1 goto ready
set "PY=py"
where py >nul 2>nul
if not errorlevel 1 goto ready
echo Please install Python 3.12 from python.org and enable PATH.
goto failed

:ready
"%PY%" -c "import sys; sys.exit(sys.version_info < (3,11))"
if errorlevel 1 (
  echo Please install Python 3.11 or 3.12.
  goto failed
)
"%PY%" -c "import numpy, PIL, pygame" >nul 2>nul
if not errorlevel 1 goto run
echo Installing missing packages locally from PyPI...
"%PY%" -m pip install --disable-pip-version-check --target ".venv\packages" --upgrade -r requirements.txt
if errorlevel 1 goto failed

:run
if not "%~1"=="" goto custom
"%PY%" main.py scenes\three.rt --out three.png
if errorlevel 1 goto failed
"%PY%" main.py scenes\bonus.rt --width 960 --height 640 --specular --samples 2 --workers 4 --out bonus.png
if errorlevel 1 goto failed
exit /b 0

:custom
"%PY%" main.py %*
exit /b %errorlevel%

:failed
pause
exit /b 1
