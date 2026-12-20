@echo off
rem Launches the Streamlit dashboard. Double-click this file.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -c "import streamlit, plotly, ortools" 2>nul || pip install -r dashboard\requirements.txt
streamlit run dashboard\app.py
pause
