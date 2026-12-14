#!/bin/bash
# Stage 3 TRAIN-ONLY pilot on the box. Needs /root/pilot.py and /root/count-qwen-36302.json, env set up by box-setup3.sh.
# Log /root/pilot/run.log; final line PILOT-DONE or PILOT-FAIL. Outputs in /root/pilot/.
set -uo pipefail
trap 'echo PILOT-FAIL line $LINENO' ERR
set -e
cd /tmp
P=/root/neuralese/.venv/bin/python
R=/root/count-qwen-36302.json
O=/root/pilot
mkdir -p $O
nvidia-smi --query-gpu=index,name,memory.used --format=csv
$P -I /root/pilot.py capture $R $O --device cuda:0 > $O/capture.log 2>&1
tail -1 $O/capture.log
pids=()
$P -I /root/pilot.py readout $R $O --device cuda:0 > $O/readout.log 2>&1 & pids+=($!)
G=$(nvidia-smi -L | wc -l)
for i in $(seq 0 $((G-1))); do
  $P -I /root/pilot.py swap $R $O --shard $i --nshards $G --device cuda:$i > $O/swap-$i.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
$P -I /root/pilot.py report $R $O > $O/report.txt 2>&1
tail -3 $O/report.txt
df -h / | tail -1
echo PILOT-DONE
