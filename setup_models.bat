@echo off
setlocal
chcp 65001 > nul
cd /d "%~dp0"

set "VENV_PYTHON=.venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo [ERROR] .venv was not found. Run setup.bat first.
    exit /b 1
)

rem Its dependencies are already installed, and --no-deps keeps the current numpy and onnxruntime.
"%VENV_PYTHON%" -c "import onnx_asr" > nul 2>&1
if errorlevel 1 "%VENV_PYTHON%" -m pip install --no-deps "onnx-asr==0.13.0"
if errorlevel 1 (
    echo [ERROR] Could not install onnx-asr.
    exit /b 1
)

"%VENV_PYTHON%" scripts\setup_models.py %*
exit /b %errorlevel%
