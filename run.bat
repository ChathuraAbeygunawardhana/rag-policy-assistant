@echo off
REM One-command setup + launch for Windows: creates venv, installs deps, starts the app.
cd /d "%~dp0"

if not exist venv (
  echo ^>^> Creating virtual environment in venv
  python -m venv venv
  if errorlevel 1 (
    echo Failed to create venv. Is Python 3.10+ installed and on PATH?
    exit /b 1
  )
)
call venv\Scripts\activate.bat

echo ^>^> Installing dependencies
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q

if not exist .env (
  copy .env.example .env >nul
  echo.
  echo Created .env. Open it, set GROQ_API_KEY and GEMINI_API_KEY ^(both free^), then run run.bat again.
  exit /b 0
)

echo ^>^> Starting DocChat ^(needs GROQ_API_KEY and GEMINI_API_KEY in .env^)
streamlit run app.py
