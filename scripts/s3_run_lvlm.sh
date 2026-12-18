#!/bin/bash
# S3.7 end-to-end LVLM probe. Resumable; a failing stage does not stop the others.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
N=${N:-100}
LOG=logs/S3
run() { echo "=== $(date '+%F %T') $*"; "$@" || echo "!!! FAILED: $*"; }
# cross-tower transfer (the A-direction question)
run $PY scripts/s3_lvlm_probe.py llava    eva_vit_g_blip2opt $N >> $LOG/lvlm_llava_eva.log 2>&1
run $PY scripts/s3_lvlm_probe.py blip2opt clip_vit_l_llava   $N >> $LOG/lvlm_blip2_clip.log 2>&1
# same-tower references (source tower == target's own vision tower)
run $PY scripts/s3_lvlm_probe.py llava    clip_vit_l_llava   $N >> $LOG/lvlm_llava_clip.log 2>&1
run $PY scripts/s3_lvlm_probe.py blip2opt eva_vit_g_blip2opt $N >> $LOG/lvlm_blip2_eva.log 2>&1
run $PY scripts/s3_lvlm_analysis.py > $LOG/lvlm_analysis.log 2>&1
echo "=== $(date '+%F %T') LVLM DONE"
