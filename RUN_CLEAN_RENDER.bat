@echo off
cd /d "%~dp0"
echo =====================================================
echo  Clean Short Renderer - crops game area, 1080x1920
echo =====================================================
call .venv\Scripts\activate
python render_clean_shorts.py
