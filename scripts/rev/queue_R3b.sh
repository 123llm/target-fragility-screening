# R3b: GSD experiment (0.6 m and 1.2 m) on E_sub300 for the six frozen targets, encoder-level attacks at 16/255.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/R3/queue.log
run() { echo "=== $(date "+%F %T") $*" >> $L; "$@" >> logs/R3/R3b.log 2>&1; echo "=== rc=$?" >> $L; }
while pgrep -f "queue_R3a.sh" > /dev/null; do sleep 60; done
run $PY scripts/rev/make_gsd.py --set E_sub300 --factors 2,4 --eps 16
SPEC=""
for f in 2 4; do
  J="earthvqa:E_sub300:gsdclean:d$f:0:s0,gsdrand:d$f:16:s1,gsdenc:eva_vit_g_blip2opt~d$f:16:s0,gsdenc:clip_vit_l_llava~d$f:16:s0,gsdenc:qwen2vl_vit~d$f:16:s0"
  SPEC="${SPEC:+$SPEC;}$J"
done
for t in qwen2vl llava minigptv2 blip2t5 instructblip blip2opt; do
  for f in 2 4; do run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set E_sub300 --cond gsdclean:d$f:0:s0; done
  run $PY scripts/rev/run_eval_rev.py --target $t --spec "$SPEC"
done
echo "=== R3b_DONE $(date "+%F %T")" >> $L
