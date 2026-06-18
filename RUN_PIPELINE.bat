@echo off
title CRUSHER11 - Pokemon Unite Shorts Pipeline
cd /d "%~dp0"
echo.
echo ============================================================
echo  CRUSHER11 VOD STUDIO - Running Full E2E Pipeline
echo  VOD: https://www.youtube.com/live/eqkPHDx1gRA
echo ============================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    echo [OK] venv activated
) else (
    echo [WARN] No .venv found, using system Python
)

echo.
echo Starting pipeline... Output goes to data\final_outputs\
echo.
python run_this_vod.py

echo.
echo ============================================================
echo  Pipeline finished. Check data\final_outputs\ for results.
echo ============================================================
pause
