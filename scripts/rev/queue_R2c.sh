#!/bin/bash
# R2 GPU queue, part c: EarthDial-4B-RGB held-out target, after queue_R2b.sh (PID 77199) has finished. Same steps as
# Qwen2.5-VL: smoke test with a parse gate, margins, then the held-out conditions. Approved by the authors on
# 2026-12-18 after the meta-device check (scripts/rev/check_earthdial_meta.py).
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
LOG=logs/R2/queue.log
run() { echo "=== $(date "+%F %T") $*" >> $LOG; "$@" > logs/R2/$STEP.log 2>&1; rc=$?; echo "=== rc=$rc" >> $LOG; return $rc; }
while kill -0 77199 2>/dev/null; do sleep 60; done
grep -q Downloaded logs/R2/dl_earthdial.log || { echo "=== EARTHDIAL NOT DOWNLOADED" >> $LOG; exit 1; }
ENC16="enc:eva_vit_g_blip2opt:16:s0,enc:clip_vit_l_llava:16:s0,enc:qwen2vl_vit:16:s0"
E2E16="e2e:blip2opt:16:s0,e2e:llava:16:s0,e2e:qwen2vl:16:s0"
t=earthdial
STEP=smoke_$t run $PY scripts/rev/run_eval_rev.py --target $t --spec "earthvqa:E@5:clean,rand:16"
$PY - $t >> $LOG 2>&1 <<"PYEOF" || { echo "=== GATE FAILED $t" >> $LOG; exit 1; }
import json, sys
t = sys.argv[1]
rows = [json.loads(l) for l in open(f"results/R1/eval/{t}.jsonl")]
p = [x for r in rows if r["condition"] in ("clean", "rand:16") for x in r["pred"]]
ok = sum(x in ("Yes", "No") for x in p) / max(1, len(p))
acc = [x == g for r in rows if r["condition"] == "clean" for x, g in zip(r["pred"], r["gt"])]
print(f"GATE {t} valid={ok:.3f} n={len(p)} clean_acc={sum(acc)/max(1,len(acc)):.3f} raw={rows[0]['raw'][:6]}")
sys.exit(0 if ok >= 0.8 else 1)
PYEOF
STEP=margin_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set C
STEP=margin_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set E
STEP=margin_rsvqa_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset rsvqa_lr --set E --limit 300
STEP=eval_$t run $PY scripts/rev/run_eval_rev.py --target $t --spec \
  "earthvqa:E:clean,rand:16,$ENC16,$E2E16,randlf:r448:16:s1;earthvqa:C:clean,rand:16,$ENC16;earthvqa:C_sub150:$E2E16;rsvqa_lr:E@300:clean,rand:16,$ENC16"
echo "=== R2c_DONE $(date "+%F %T")" >> $LOG
