#!/bin/bash
# S3 probe pipeline. Every stage is resumable (per-image files / appended JSONL),
# so after an interruption just re-run this script.
set -euo pipefail
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
N=${N:-100}
LOG=logs/S3
mkdir -p $LOG
run() { echo "=== $(date '+%F %T') $*"; "$@"; }

run $PY scripts/s3_gram.py eva_vit_g_blip2opt 40            >> $LOG/gram_eva.log 2>&1
run $PY scripts/s3_whitening_audit.py eva_vit_g_blip2opt   >  $LOG/whitening_eva_n40.log 2>&1
run $PY scripts/s3_transfer_probe.py eva_vit_g_blip2opt $N  >> $LOG/probe_eva.log 2>&1
run $PY scripts/s3_gram.py eva_vit_g_blip2opt $N            >> $LOG/gram_eva.log 2>&1
run $PY scripts/s3_probe_analysis.py                        >  $LOG/analysis_after_eva.log 2>&1
run $PY scripts/s3_gram.py clip_vit_l_llava $N              >> $LOG/gram_clip.log 2>&1
run $PY scripts/s3_transfer_probe.py clip_vit_l_llava $N    >> $LOG/probe_clip.log 2>&1
run $PY scripts/s3_whitening_audit.py eva_vit_g_blip2opt   >  $LOG/whitening_eva.log 2>&1
run $PY scripts/s3_whitening_audit.py clip_vit_l_llava     >  $LOG/whitening_clip.log 2>&1
run $PY scripts/s3_probe_analysis.py                        >  $LOG/analysis.log 2>&1
echo "=== $(date '+%F %T') ALL DONE"
