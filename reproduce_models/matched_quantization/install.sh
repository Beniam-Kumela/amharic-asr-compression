#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -m)" == arm64 && "$(uname -s)" == Darwin ]] || { echo 'Use native arm64 Python on Apple Silicon macOS'; exit 1; }
"${PYTHON_BOOTSTRAP:-python3.11}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'mlx==0.32.5' 'torch==2.6.0' 'transformers==4.51.3' 'numpy==1.26.4' scipy soundfile 'jiwer==3.1.0' sentencepiece protobuf psutil matplotlib
.venv/bin/python -c 'import mlx.core as mx,torch; print(mx.default_device()); x=mx.ones((2,64)); q,s,b=mx.quantize(x,group_size=64,bits=4); y=mx.quantized_matmul(x,q,s,b,group_size=64,bits=4); mx.eval(y); print(y); print("MPS:",torch.backends.mps.is_available())'

.venv/bin/python -m pip check
.venv/bin/python test_math.py
