#!/bin/bash
# Stage 3 box setup (main branch). Log: /root/setup.log; final line SETUP-OK or SETUP-FAIL.
set -uo pipefail
trap 'echo SETUP-FAIL line $LINENO' ERR
set -e
export UV_NO_CACHE=1
cd /root
[ -d neuralese ] || git clone https://github.com/ckir/neuralese.git
cd neuralese
git fetch -q origin && git checkout -q main && git reset -q --hard origin/main
git log --oneline -1
uv python install 3.14
uv venv -q -p 3.14 .venv
uv pip install -q -p .venv/bin/python --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
uv pip install -q -p .venv/bin/python -r /root/box-reqs.txt
uv pip install -q -p .venv/bin/python --no-deps -e .
.venv/bin/python -c "import torch,transformers,sys; print(sys.version.split()[0], torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_controls.py -k cuda -rA 2>&1 | tail -8
.venv/bin/neuralese stage0 check --model qwen --format float32 --device cuda 2>&1 | tail -5
df -h / | tail -1
echo SETUP-OK
