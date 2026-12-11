#!/bin/bash
# Stage 0 count: both models, float32, same 506-question sample. No set -e.
cd /home/user/Development/Python/neuralese || exit 2
D=docs/measurements/stage0
sleep 20
for model in pythia qwen; do
  out="$D/count-$model.json"
  rm -f "$out" "$out.phases.jsonl"
  OMP_NUM_THREADS=4 timeout 5400 uv run neuralese stage0 count --model "$model" --format float32 --sample 506 --out "$out" > /dev/null 2> "$D/count-$model.stderr.txt"
  echo "count-$model exit=$?" >> "$D/exit-codes.txt"
done
cat /proc/loadavg >> "$D/exit-codes.txt"
