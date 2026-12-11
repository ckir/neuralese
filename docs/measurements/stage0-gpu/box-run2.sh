#!/bin/bash
# Train+development counts with worked examples on all non-test questions. Results in /root/runs2.
cd /root/neuralese || exit 2
git fetch -q origin && git reset -q --hard origin/feat/stage0-stage1
git log --oneline -1 > /root/runs2/code.txt
for m in qwen pythia; do
  .venv/bin/neuralese stage0 count --model $m --format float32 --device cuda --sample 36302 --examples 3 \
    --out /root/runs2/count-$m-36302.json > /dev/null 2> /root/runs2/count-$m-36302.stderr.txt
  echo "$m exit $?" >> /root/runs2/exit.txt
done
echo ALL-DONE >> /root/runs2/exit.txt
