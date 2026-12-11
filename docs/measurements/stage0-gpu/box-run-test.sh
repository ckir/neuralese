#!/bin/bash
# The one-time test count for the selected model (Qwen), with worked examples. Results in /root/runs-test.
cd /root/neuralese || exit 2
git fetch -q origin && git reset -q --hard origin/feat/stage0-stage1
git log --oneline -1 > /root/runs-test/code.txt
.venv/bin/neuralese stage0 count --final-test --model qwen --format float32 --device cuda --examples 3 \
  --out /root/runs-test/final-test-qwen.json > /dev/null 2> /root/runs-test/final-test-qwen.stderr.txt
echo "qwen exit $?" >> /root/runs-test/exit.txt
echo ALL-DONE >> /root/runs-test/exit.txt
