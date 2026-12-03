@echo off
setlocal EnableExtensions
title im_Translator Web UI

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "IM_TRANSLATOR_HOME=%ROOT%"
set "IM_TRANSLATOR_WIN_ROOT=%ROOT%"
set "HF_HOME=%ROOT%\models\hf_cache"
set "TORCH_HOME=%ROOT%\models\torch_cache"
set "WSLENV=IM_TRANSLATOR_WIN_ROOT/p"

echo Starting im_Translator Web UI at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul & start \"\" http://127.0.0.1:8000"

if exist "%ROOT%\.venv\Scripts\im-translator.exe" (
    "%ROOT%\.venv\Scripts\im-translator.exe" serve --host 127.0.0.1 --port 8000
) else (
    wsl.exe -e bash -lc 'export IM_TRANSLATOR_HOME="$IM_TRANSLATOR_WIN_ROOT" HF_HOME="$IM_TRANSLATOR_WIN_ROOT/models/hf_cache" TORCH_HOME="$IM_TRANSLATOR_WIN_ROOT/models/torch_cache"; if [ -d "$HF_HOME/hub" ]; then export HF_HUB_OFFLINE=1; fi; BIN="$HOME/.venvs/im_translator/bin/im-translator"; if [ ! -x "$BIN" ]; then BIN=im-translator; fi; exec "$BIN" serve --host 127.0.0.1 --port 8000'
)
pause
