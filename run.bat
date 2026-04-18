@echo off
echo Starting Time Series Forecast Dashboard...
call venv\Scripts\activate.bat
streamlit run app.py
pause
