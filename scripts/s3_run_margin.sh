#!/bin/bash
# S3 audit tail: rho analysis + clean-image target margin m_T (resumable).
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
LOG=logs/S3
run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED: $*"; }
run $PY scripts/s3_rho_analysis.py > $LOG/rho_analysis.log 2>&1
run $PY scripts/s3_margin.py run llava 100 >> $LOG/margin_llava.log 2>&1
run $PY scripts/s3_margin.py run blip2opt 100 >> $LOG/margin_blip2.log 2>&1
run $PY scripts/s3_margin.py analyze > $LOG/margin_analysis.log 2>&1
echo "=== $(date '+%F %T') MARGIN DONE"
