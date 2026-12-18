#!/bin/bash
# S3-R2 confirmatory probe (DECISIONS.md A4): fresh images [100, 300), separate outputs.
# Resumable: every stage appends per-image rows / skips existing files.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
export S3_IMG_START=100
export S3_OUT=results/S3R2/transfer_probe_rows.jsonl
export S3_ADV=data_derived/cache/S3R2/adv
export S3_LVLM_OUT=results/S3R2/lvlm_probe_rows.jsonl
export S3_MARGIN_OUT=results/S3R2/margin_rows.jsonl
N=${N:-200}
LOG=logs/S3R2
mkdir -p $LOG results/S3R2 $S3_ADV
run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED: $*"; }
run $PY scripts/s3_transfer_probe.py eva_vit_g_blip2opt $N >> $LOG/probe_eva.log 2>&1
run $PY scripts/s3_transfer_probe.py clip_vit_l_llava   $N >> $LOG/probe_clip.log 2>&1
run $PY scripts/s3_lvlm_probe.py llava    eva_vit_g_blip2opt $N >> $LOG/lvlm_llava_eva.log 2>&1
run $PY scripts/s3_margin.py run llava $N >> $LOG/margin_llava.log 2>&1
run $PY scripts/s3_lvlm_probe.py blip2opt clip_vit_l_llava   $N >> $LOG/lvlm_blip2_clip.log 2>&1
run $PY scripts/s3_margin.py run blip2opt $N >> $LOG/margin_blip2.log 2>&1
run $PY scripts/s3r2_analysis.py > $LOG/r2_analysis.log 2>&1
echo "=== $(date '+%F %T') S3R2 DONE"
tail -n 40 $LOG/r2_analysis.log
