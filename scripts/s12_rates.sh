#!/bin/bash
# S12 throughput measurements (SMOKE=1, calibration images 3-4): per-image margin / feature rates + Gram batch bench
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export SMOKE=1 LIMIT=4 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/S12_smoke/rates.log
run() { echo "=== $(date '+%F %T') $*" >> $L; "$@" >> $L 2>&1 || { echo "!!! FAILED: $*" | tee -a $L; exit 1; }; }
run $PY scripts/run_attack.py --attack rand --dataset earthvqa --set C --eps 1,2,4,8,12,16 --limit 4
for t in llava blip2opt qwen2vl; do run $PY scripts/run_margin.py --target $t --dataset earthvqa --set C --limit 4; done
run $PY scripts/run_features.py --dataset earthvqa --set C --conditions rand:1,rand:2,rand:4,rand:8,rand:12,rand:16 --limit 4
run $PY tests/bench_gram_batch.py
echo "RATES ALLDONE $(date '+%F %T')" | tee -a $L
