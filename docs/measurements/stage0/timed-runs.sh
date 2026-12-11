#!/bin/bash
# Timed stage 0 runs: four combinations, twice. No set -e: a failed run is a result.
# OMP_NUM_THREADS=4 (measured: default 8 threads is slower on this machine); 2400 s cap per run (exit 124 = cut off).
cd /home/user/Development/Python/neuralese || exit 2
D=docs/measurements/stage0
mkdir -p "$D"
: > "$D/exit-codes.txt"
sleep 20
for run in 1 2; do
  for model in pythia qwen; do
    for fmt in float32 bfloat16; do
      out="$D/measure-$model-$fmt-run$run.json"
      rm -f "$out" "$out.phases.jsonl"
      OMP_NUM_THREADS=4 timeout 2400 uv run neuralese stage0 measure --model "$model" --format "$fmt" --out "$out" > /dev/null 2> "$D/measure-$model-$fmt-run$run.stderr.txt"
      echo "measure-$model-$fmt-run$run exit=$?" >> "$D/exit-codes.txt"
    done
  done
done
cat /proc/loadavg >> "$D/exit-codes.txt"
