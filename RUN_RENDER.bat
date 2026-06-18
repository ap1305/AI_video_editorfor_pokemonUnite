@echo off
cd /d "%~dp0"
echo =====================================================
echo  Running Creative Render with Qwen AI pipeline
echo =====================================================
call .venv\Scripts\activate
python rerender_local.py
echo.
echo Done! Check data\final_outputs\ for your Shorts.
pause
