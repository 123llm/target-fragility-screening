#!/bin/bash
# Re-run of the LLaVA leg of s3_run_margin.sh after the Llama "▁" token-id fix.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
echo "=== $(date '+%F %T') margin llava (rerun)" >> logs/S3/margin_llava.log
$PY scripts/s3_margin.py run llava 100 >> logs/S3/margin_llava.log 2>&1 || echo "!!! FAILED llava" >> logs/S3/margin_llava.log
$PY scripts/s3_margin.py analyze > logs/S3/margin_analysis.log 2>&1
tail -n 3 logs/S3/margin_llava.log
grep -A12 '=== llava' logs/S3/margin_analysis.log
