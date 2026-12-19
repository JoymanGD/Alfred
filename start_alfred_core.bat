@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

if not defined ALFRED_OLLAMA_MODEL set "ALFRED_OLLAMA_MODEL=hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M"
if not defined ALFRED_VISION_MODEL set "ALFRED_VISION_MODEL=%ALFRED_OLLAMA_MODEL%"
rem auto: llama.cpp with MTP when setup_models.bat has installed it, otherwise Ollama.
if not defined ALFRED_LLM_BACKEND set "ALFRED_LLM_BACKEND=auto"
rem auto: FLUX.2 Klein with Z-Image-Turbo as the fallback. The ALFRED_IMAGE_* values below belong to Z-Image.
if not defined ALFRED_IMAGE_BACKEND set "ALFRED_IMAGE_BACKEND=auto"
if not defined ALFRED_VANE_URL set "ALFRED_VANE_URL=http://127.0.0.1:3000"
if not defined ALFRED_SEARXNG_URL set "ALFRED_SEARXNG_URL=http://127.0.0.1:8080"
set "ALFRED_IMAGE_MODEL_ID=Tongyi-MAI/Z-Image-Turbo"
set "ALFRED_IMAGE_TORCH_DTYPE=bf16"
set "ALFRED_IMAGE_DEVICE=cuda"
set "ALFRED_IMAGE_STEPS=8"
set "ALFRED_IMAGE_WIDTH=512"
set "ALFRED_IMAGE_HEIGHT=512"
set "ALFRED_IMAGE_GUIDANCE_SCALE=0"
set "ALFRED_IMAGE_SAMPLER=euler_a"
set "ALFRED_IMAGE_ATTENTION_BACKEND="
set "ALFRED_IMAGE_COMPILE=1"
set "ALFRED_IMAGE_CPU_OFFLOAD=1"
set "ALFRED_TTS_GAIN=2.8"
set "ALFRED_TTS_VOICE_INSTRUCT=male, low pitch"
set "ALFRED_LOG="
set "ALFRED_LOG_DIR=%~dp0logs"
set "PYTHONUNBUFFERED=1"

set "ALFRED_PYTHON=%~dp0.venv\Scripts\python.exe"
if exist "%ALFRED_PYTHON%" goto run_alfred

set "ALFRED_PYTHON=%LocalAppData%\Programs\Python\Python311\python.exe"
if exist "%ALFRED_PYTHON%" goto run_alfred

set "ALFRED_PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
if exist "%ALFRED_PYTHON%" goto run_alfred

set "ALFRED_PYTHON=%LocalAppData%\Programs\Python\Python310\python.exe"
if exist "%ALFRED_PYTHON%" goto run_alfred

where python > nul 2>&1
if errorlevel 1 (
  echo Python not found.
  echo Run setup.bat first.
  exit /b 1
)
set "ALFRED_PYTHON=python"

:run_alfred
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_searxng.ps1"
echo Starting Alfred with model: %ALFRED_OLLAMA_MODEL%, backend: %ALFRED_LLM_BACKEND%
echo Camera and screen model: %ALFRED_VISION_MODEL%
echo Running Python: %ALFRED_PYTHON%
echo Session logs directory: %ALFRED_LOG_DIR%
echo This is the Alfred core window. Use start_chat.bat or start_voice.bat for input.
"%ALFRED_PYTHON%" -u alfred-bot.py --mode core
set "ALFRED_EXIT=%errorlevel%"

if not "%ALFRED_EXIT%"=="0" (
  echo Alfred exited with error code %ALFRED_EXIT%.
  echo Check the newest log file in: %ALFRED_LOG_DIR%
  pause
  exit /b %ALFRED_EXIT%
)

echo Alfred stopped.
exit /b 0
