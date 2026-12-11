#!/bin/bash
# Sets up the neuralese environment on the rented GPU box. Log: /root/setup.log
set -euo pipefail
export UV_NO_CACHE=1
cd /root
[ -d neuralese ] || git clone --branch feat/stage0-stage1 https://github.com/ckir/neuralese.git
cd neuralese
git fetch -q origin && git checkout -q feat/stage0-stage1 && git reset -q --hard origin/feat/stage0-stage1
uv python install 3.14
uv venv -q -p 3.14 .venv
uv pip install -q -p .venv/bin/python --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
uv pip install -q -p .venv/bin/python -r /root/box-reqs.txt
uv pip install -q -p .venv/bin/python --no-deps -e .
.venv/bin/python -c "import torch,transformers,sys; print(sys.version.split()[0], torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
df -h / | tail -1
echo SETUP-OK
