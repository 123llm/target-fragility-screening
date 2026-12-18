#!/bin/bash
# S7 re-smoke (after the vision-tower quantisation fix) + tower tests + S8 estimator tests
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/home/llm123/paper/LVLM/venv/bin/python
mkdir -p logs/S8
for m in llava qwen2vl minigptv2; do $PY scripts/s7_smoke.py $m > logs/S7/$m.log 2>&1 || echo "FAILED smoke $m"; done
$PY tests/test_towers.py > logs/S7/test_towers.log 2>&1 || echo "FAILED test_towers"
$PY tests/test_s8_estimators.py > logs/S8/test_s8_estimators.log 2>&1 || echo "FAILED test_s8_estimators"
tail -n 2 logs/S7/test_towers.log logs/S8/test_s8_estimators.log
echo ALLDONE
