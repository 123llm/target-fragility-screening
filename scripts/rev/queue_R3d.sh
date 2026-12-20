# R3d: RSVQA-LR calibration tiles for EarthDial (and VHM), so that TFS can be tested on a remote sensing VLM in a
# domain where it answers well; runs after R3bc.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/R3/queue.log
run() { echo "=== $(date "+%F %T") $*" >> $L; "$@" >> logs/R3/R3d.log 2>&1; rc=$?; echo "=== rc=$rc" >> $L; return $rc; }
while ! grep -q "R3bc_DONE" $L; do sleep 120; done
ENC="enc:eva_vit_g_blip2opt:16:s0,enc:clip_vit_l_llava:16:s0,enc:qwen2vl_vit:16:s0"
run $PY scripts/rev/run_margin_rev.py --target earthdial --dataset rsvqa_lr --set C
run $PY scripts/rev/run_eval_rev.py --target earthdial --spec "rsvqa_lr:C:clean,rand:16,$ENC"
if grep -q "VHM_DONE" $L; then
  run $PY scripts/rev/run_margin_rev.py --target vhm --dataset rsvqa_lr --set C
  run $PY scripts/rev/run_margin_rev.py --target vhm --dataset rsvqa_lr --set E --limit 300
  run $PY scripts/rev/run_eval_rev.py --target vhm --spec "rsvqa_lr:C:clean,rand:16,$ENC;rsvqa_lr:E@300:clean,rand:16,$ENC"
fi
echo "=== R3d_DONE $(date "+%F %T")" >> $L
