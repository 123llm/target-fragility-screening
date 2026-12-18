#!/bin/bash
# F2 (DECISIONS F8): synthetic analysis test incl. F2, then a GPU smoke of the Gram eigenpair cache + run_rho.py
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/S12_smoke/f2_check.log
echo "=== $(date '+%F %T') synth_e2e (with F2)" >> $L
SYNTH=1 LIMIT=300 $PY tests/synth_e2e.py >> $L 2>&1 || { echo "!!! FAILED synth_e2e" | tee -a $L; exit 1; }
for t in eva_vit_g_blip2opt clip_vit_l_llava; do
  echo "=== $(date '+%F %T') run_gram $t (smoke, C_sub150[:4])" >> $L
  SMOKE=1 LIMIT=4 $PY scripts/run_gram.py --tower $t --dataset earthvqa --set C_sub150 --limit 4 >> $L 2>&1 || { echo "!!! FAILED gram $t" | tee -a $L; exit 1; }
done
echo "=== $(date '+%F %T') run_rho (smoke, C_sub100[:4])" >> $L
SMOKE=1 LIMIT=4 $PY scripts/run_rho.py --dataset earthvqa --set C_sub100 --limit 4 >> $L 2>&1 || { echo "!!! FAILED rho" | tee -a $L; exit 1; }
echo "F2 ALLDONE $(date '+%F %T')" | tee -a $L
