#!/bin/bash
# R2 (second revision, post hoc) GPU queue on the local RTX 4080. One model resident at a time. Resumable: every
# runner skips rows that exist. Log: logs/R2/queue.log.
#   1. resolution-matched random-sign control (randlf) for the six frozen targets and InternVL2.5 (EarthVQA E)
#   2. EarthDial-4B-RGB (remote-sensing LVLM) and 3. Qwen2.5-VL-7B as held-out targets: smoke test with a parse
#      gate, then margins and the same conditions as the InternVL2.5 held-out target.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
LOG=logs/R2/queue.log
M=/home/llm123/paper/LVLM/models
run() { echo "=== $(date '+%F %T') $*" >> $LOG; "$@" > logs/R2/$STEP.log 2>&1; rc=$?; echo "=== rc=$rc" >> $LOG; return $rc; }

until grep -q '^done' logs/R2/randlf_gen.log 2>/dev/null; do sleep 60; done

for t in instructblip blip2opt blip2t5 llava minigptv2 qwen2vl internvl25; do
  case $t in instructblip|blip2opt|blip2t5) s=224;; llava) s=336;; *) s=448;; esac
  v="--verify 12"; [ $t = internvl25 ] && v=""
  STEP=randlf_$t run $PY scripts/rev/run_eval_rev.py --target $t $v --spec "earthvqa:E:randlf:r$s:16:s1"
done

ENC16="enc:eva_vit_g_blip2opt:16:s0,enc:clip_vit_l_llava:16:s0,enc:qwen2vl_vit:16:s0"
E2E16="e2e:blip2opt:16:s0,e2e:llava:16:s0,e2e:qwen2vl:16:s0"
gate() {   # parse validity of the smoke rows (clean + rand:16 on 5 images) must be >= 0.8
  $PY - "$1" <<'EOF'
import json, sys
t = sys.argv[1]
rows = [json.loads(l) for l in open(f"results/R1/eval/{t}.jsonl")]
p = [x for r in rows if r["condition"] in ("clean", "rand:16") for x in r["pred"]]
ok = sum(x in ("Yes", "No") for x in p) / max(1, len(p))
acc = [x == g for r in rows if r["condition"] == "clean" for x, g in zip(r["pred"], r["gt"])]
print(f"GATE {t} valid={ok:.3f} n={len(p)} clean_acc={sum(acc)/max(1,len(acc)):.3f} raw={rows[0]['raw'][:6]}")
sys.exit(0 if ok >= 0.8 else 1)
EOF
}
for pair in earthdial:EarthDial_4B_RGB qwen25vl:Qwen2.5-VL-7B-Instruct; do
  t=${pair%%:*}; d=${pair#*:}
  until grep -q "Downloaded" logs/R2/dl_$t.log 2>/dev/null; do sleep 120; done
  STEP=smoke_$t run $PY scripts/rev/run_eval_rev.py --target $t --spec "earthvqa:E@5:clean,rand:16"
  gate $t >> $LOG 2>&1 || { echo "=== GATE FAILED $t" >> $LOG; continue; }
  STEP=margin_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set C
  STEP=margin_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset earthvqa --set E
  STEP=margin_rsvqa_$t run $PY scripts/rev/run_margin_rev.py --target $t --dataset rsvqa_lr --set E --limit 300
  STEP=eval_$t run $PY scripts/rev/run_eval_rev.py --target $t --spec \
    "earthvqa:E:clean,rand:16,$ENC16,$E2E16,randlf:r448:16:s1;earthvqa:C:clean,rand:16,$ENC16;earthvqa:C_sub150:$E2E16;rsvqa_lr:E@300:clean,rand:16,$ENC16"
done
echo "=== ALL_DONE $(date '+%F %T')" >> $LOG
