#!/usr/bin/env bash
# One-command setup + launch for Linux/macOS: creates ./venv, installs deps, starts the app.
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

if [ ! -d venv ]; then
  echo ">> Creating virtual environment in ./venv"
  "$PY" -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

echo ">> Installing dependencies"
pip install --upgrade pip -q
pip install -r requirements.txt -q

if [ ! -f .env ]; then
  cp .env.example .env
  echo ""
  echo "Created .env. Open it, set GROQ_API_KEY and GEMINI_API_KEY (both free), then run ./run.sh again."
  exit 0
fi

echo ">> Starting DocChat (needs GROQ_API_KEY and GEMINI_API_KEY in .env)"
streamlit run app.py
