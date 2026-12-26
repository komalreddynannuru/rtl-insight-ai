@echo off
title RTL Insight AI - Desktop Launcher
cd /d "%~dp0"
echo Starting RTL Insight AI locally on your laptop...
echo (Press Ctrl+C in this window to stop the app when done.)
start "" cmd /c "timeout /t 3 /nobreak >nul && (start msedge --app=http://127.0.0.1:8501 2>nul || start http://127.0.0.1:8501)"
python -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
pause
