# R3b+c: GSD attacks; then VHM (honest remote sensing VLM, held-out procedure) once converted; then GSD target queries.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/R3/queue.log
run() { echo "=== $(date "+%F %T") $*" >> $L; "$@" >> logs/R3/R3bc.log 2>&1; rc=$?; echo "=== rc=$rc" >> $L; return $rc; }
while pgrep -f "queue_R3a.sh" > /dev/null; do sleep 60; done
run $PY scripts/rev/make_gsd.py --set E_sub300 --factors 2,4 --eps 16
# ---- VHM
while [ ! -f /home/llm123/paper/LVLM/models/vhm-7b-hf/CONVERTED_OK ]; do sleep 120; done
run $PY scripts/rev/run_eval_rev.py --target vhm --spec "earthvqa:C@100:clean"
ACC=$($PY - <<PYEOF
import json
n=c=0
for l in open("results/R1/eval/vhm.jsonl"):
    r=json.loads(l)
    if r["condition"]=="clean": n+=len(r["gt"]); c+=sum(p==g for p,g in zip(r["pred"],r["gt"]))
print(f"{c/max(n,1):.3f}")
PYEOF
)
echo "GATE vhm C@100 clean_acc=$ACC (majority 0.616)" >> $L
ENC="enc:eva_vit_g_blip2opt:16:s0,enc:clip_vit_l_llava:16:s0,enc:qwen2vl_vit:16:s0"
E2E="e2e:blip2opt:16:s0,e2e:llava:16:s0,e2e:qwen2vl:16:s0"
if $PY -c "import sys; sys.exit(0 if float(\"$ACC\") > 0.616 else 1)"; then
  run $PY scripts/rev/run_margin_rev.py --target vhm --dataset earthvqa --set C
  run $PY scripts/rev/run_margin_rev.py --target vhm --dataset earthvqa --set E
  run $PY scripts/rev/run_eval_rev.py --target vhm --spec "earthvqa:E:clean,rand:16,$ENC,$E2E,randlf:r336:16:s1;earthvqa:C:clean,rand:16,$ENC;earthvqa:C_sub150:$E2E"
  echo "=== VHM_DONE $(date "+%F %T")" >> $L
else
  echo "=== VHM_BELOW_MAJORITY skipped full run" >> $L
fi
# ---- GSD target queries
SPEC=""
for f in 2 4; do
  J="earthvqa:E_sub300:gsdclean:d$f:0:s0,gsdrand:d$f:16:s1,gsdenc:eva_vit_g_blip2opt~d$f:16:s0,gsdenc:clip_vit_l_llava~d$f:16:s0,gsdenc:qwen2vl_vit~d$f:16:s0"
  SPEC="${SPEC:+$SPEC;}$J"
done
for t in qwen2vl llava minigptv2 blip2t5 instructblip blip2opt; do
  for f in 2 4; do run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set E_sub300 --cond gsdclean:d$f:0:s0; done
  run $PY scripts/rev/run_eval_rev.py --target $t --spec "$SPEC"
done
echo "=== R3bc_DONE $(date "+%F %T")" >> $L
