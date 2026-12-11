#!/bin/bash
# Runs the stage 0 counts with the examples rule on the GPU. Results in /root/runs.
cd /root/neuralese || exit 2
for n in 5000 36302; do
  for m in qwen pythia; do
    .venv/bin/neuralese stage0 count --model $m --format float32 --device cuda --sample $n --examples 3 \
      --out /root/runs/count-$m-$n.json > /dev/null 2> /root/runs/count-$m-$n.stderr.txt
    echo "$m $n exit $?" >> /root/runs/count-exit.txt
  done
done
echo ALL-DONE >> /root/runs/count-exit.txt
