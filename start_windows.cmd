@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto :failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import torch" >nul 2>nul
if errorlevel 1 (
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :failed
)
"%PY%" -c "import streamlit, numpy, pandas, sklearn, matplotlib, plotly, scipy, yaml, pytest" >nul 2>nul
if errorlevel 1 (
  "%PY%" -m pip install -r requirements.txt || goto :failed
)
"%PY%" -m streamlit run app/main.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Start failed. Check Python 3.11 and see the PowerShell steps in README.md.
pause
exit /b 1
