@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Chua co moi truong .venv. Hay cai dat theo README.md.
    pause
    exit /b 1
)
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -m streamlit run "src\maze_robot\app\dashboard.py" --server.address 127.0.0.1 --server.port 8501
