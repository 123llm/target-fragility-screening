#!/bin/bash
# S8 dense-subspace estimator checks re-run on a pilot image (DECISIONS F9); other S8 stages resume from the checkpoint
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
echo "=== $(date '+%F %T') test_s8_estimators (dense checks on pilot image, F9)" >> logs/S8/test_s8_estimators.log
/home/llm123/paper/LVLM/venv/bin/python tests/test_s8_estimators.py >> logs/S8/test_s8_estimators.log 2>&1
echo "rc=$?"
tail -n 1 logs/S8/test_s8_estimators.log
