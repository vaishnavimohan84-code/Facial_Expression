@echo off
REM One-click local start on Windows (run from the project folder)
if not exist venv ( python -m venv venv )
call venv\Scripts\activate
pip install -r requirements.txt
if not exist .env copy .env.example .env
python app.py
