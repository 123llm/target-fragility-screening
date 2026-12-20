#!/bin/bash
# R2 GPU queue, continued (replaces queue_R2.sh after its current randlf step). EarthDial is left out until the
# authors approve running its remote code; Qwen2.5-VL starts once its download has finished and is complete.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
LOG=logs/R2/queue.log
M=/home/llm123/paper/LVLM/models
run() { echo "=== $(date "+%F %T") $*" >> $LOG; "$@" > logs/R2/$STEP.log 2>&1; rc=$?; echo "=== rc=$rc" >> $LOG; return $rc; }
while kill -0 71824 2>/dev/null; do sleep 30; done
echo "=== queue_R2b start $(date "+%F %T")" >> $LOG
for t in minigptv2 qwen2vl internvl25; do
  s=448; v="--verify 12"; [ $t = internvl25 ] && v=""
  STEP=randlf_$t run $PY scripts/rev/run_eval_rev.py --target $t $v --spec "earthvqa:E:randlf:r$s:16:s1"
done
ENC16="enc:eva_vit_g_blip2opt:16:s0,enc:clip_vit_l_llava:16:s0,enc:qwen2vl_vit:16:s0"
E2E16="e2e:blip2opt:16:s0,e2e:llava:16:s0,e2e:qwen2vl:16:s0"
while kill -0 70247 2>/dev/null; do sleep 60; done
D=$M/Qwen2.5-VL-7B-Instruct
miss=$($PY -c "import json,os,sys; d=sys.argv[1]; w=set(json.load(open(d+\"/model.safetensors.index.json\"))[\"weight_map\"].values()); print(sum(not os.path.exists(d+\"/\"+f) for f in w))" $D)
inc=$(find $D -name "*.incomplete" | wc -l)
if [ "$miss" != "0" ] || [ "$inc" != "0" ]; then echo "=== QWEN25VL DOWNLOAD INCOMPLETE missing=$miss incomplete=$inc" >> $LOG; exit 1; fi
echo Downloaded >> logs/R2/dl_qwen25vl.log
t=qwen25vl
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
echo "=== R2b_DONE $(date "+%F %T")" >> $LOG
