#!/bin/bash
# S8 estimator tests (resumable via results/S8_diagnostics/estimators.partial.json) + Qwen tower fidelity diagnosis
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
PY=/home/llm123/paper/LVLM/venv/bin/python
mkdir -p logs/S8
echo "=== $(date '+%F %T') test_s8_estimators" >> logs/S8/test_s8_estimators.log
$PY tests/test_s8_estimators.py >> logs/S8/test_s8_estimators.log 2>&1 || echo "FAILED test_s8_estimators"
echo "=== $(date '+%F %T') diag_qwen_fidelity" >> logs/S8/diag_qwen_fidelity.log
$PY tests/diag_qwen_fidelity.py >> logs/S8/diag_qwen_fidelity.log 2>&1 || echo "FAILED diag_qwen_fidelity"
tail -n 3 logs/S8/test_s8_estimators.log logs/S8/diag_qwen_fidelity.log
echo ALLDONE
