#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
inference_python="${1:-python3.14}"
"$inference_python" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps nvidia-cudnn-frontend==1.30.0
.venv/bin/python -m pip install --no-deps -e .
echo 'Environment ready. Authenticate to the private Hugging Face models, then run:'
echo '.venv/bin/python -m first_letters_inference prepare --model all'
