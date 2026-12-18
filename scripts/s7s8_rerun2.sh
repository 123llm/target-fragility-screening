#!/bin/bash
# S7 tower test (amended fidelity criteria, DECISIONS F5) + S8 estimator tests (resumable checkpoint)
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
PY=/home/llm123/paper/LVLM/venv/bin/python
echo "=== $(date "+%F %T") test_towers (amended)" >> logs/S7/test_towers.log
$PY tests/test_towers.py >> logs/S7/test_towers.log 2>&1 || echo "FAILED test_towers"
echo "=== $(date "+%F %T") test_s8_estimators" >> logs/S8/test_s8_estimators.log
$PY tests/test_s8_estimators.py >> logs/S8/test_s8_estimators.log 2>&1 || echo "FAILED test_s8_estimators"
tail -n 2 logs/S7/test_towers.log logs/S8/test_s8_estimators.log
echo ALLDONE
