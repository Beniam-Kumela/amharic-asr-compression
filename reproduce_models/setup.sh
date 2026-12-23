#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
# Never silently upgrade the original training environment. Reuse if compatible.
if [[ ! -x "$AMH_ENV/bin/python" ]]; then
    case ${ENV_MANAGER:-conda} in
        conda) command -v conda >/dev/null || { echo 'Initialize conda/Miniforge first.' >&2; exit 1; }
            conda create -y -c conda-forge -p "$AMH_ENV" python=3.10.14 pip ;;
        venv) "${PYTHON_BIN:-python3.10}" -m venv "$AMH_ENV" ;;
        *) echo 'ENV_MANAGER must be conda or venv' >&2; exit 1 ;;
    esac
    "$AMH_ENV/bin/python" -m pip install 'torch==2.4.1' --index-url https://download.pytorch.org/whl/cu121
    "$AMH_ENV/bin/python" -m pip install -r requirements.txt
fi
PY="$AMH_ENV/bin/python"
"$PY" - <<'PY'
import sys, importlib.metadata as m
assert sys.version_info[:2]==(3,10), sys.version
expected={'torch':'2.4.1+cu121','transformers':'4.51.3','datasets':'3.6.0','numpy':'1.26.4','scipy':'1.14.1','soundfile':'0.12.1','jiwer':'3.1.0','safetensors':'0.5.3','huggingface-hub':'0.31.4','tokenizers':'0.21.4'}
for k,v in expected.items():
    actual=m.version(k)
    if actual!=v: raise SystemExit(f'{k}: expected {v}, got {actual}. Use a fresh AMH_ENV, not an in-place upgrade.')
print('Historical core package versions match.')
PY
# Optional plot packages: install only if missing; do not upgrade core packages.
"$PY" -c 'import pandas,matplotlib' || "$PY" -m pip install 'pandas==2.2.3' 'matplotlib==3.9.4' 'numpy==1.26.4'
"$PY" -m pip check
"$PY" -m pip freeze > "$W2V_WORK/pip-freeze.txt"
"$PY" test_gate_math.py
"$PY" selftest.py
(cd fleurs && "$PY" test_local.py)
