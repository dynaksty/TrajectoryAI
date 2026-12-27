#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    python3.11 -m venv .venv
fi
python_exe=.venv/bin/python
if ! "$python_exe" -c 'import torch' 2>/dev/null; then
    "$python_exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
if ! "$python_exe" -c 'import streamlit, numpy, pandas, sklearn, matplotlib, plotly, scipy, yaml, pytest' 2>/dev/null; then
    "$python_exe" -m pip install -r requirements.txt
fi
exec "$python_exe" -m streamlit run app/main.py
