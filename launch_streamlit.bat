@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0Lib\site-packages"
"C:\Users\Adarsh Pradeep\AppData\Local\Programs\Python\Python310\python.exe" -m streamlit run "%~dp0streamlit_app.py" --server.headless true --server.port 8501 1>"%~dp0streamlit.log" 2>"%~dp0streamlit.err.log"
