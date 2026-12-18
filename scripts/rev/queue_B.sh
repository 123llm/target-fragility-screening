#!/bin/bash
# R1 stages B-E (post hoc), chained after stage A on the same RTX 4080. One model resident at a time. Resumable.
#  E0 smoke test of the held-out InternVL2.5-8B target (3 images)
#  C  transfer-enhanced encoder attacks: momentum + input diversity (encmi) and leave-one-family-out ensembles (ensmi)
#  B  A-e2e seed-1 retest (e2er) on E_sub300, and the design-question (cross-prompt) control
#  E  InternVL2.5-8B (fourth encoder family) on the frozen conditions, C and E splits, plus the matched controls
#  D  controlled resolution: Qwen2-VL read at 224^2 and 672^2 instead of the frozen 448^2
set -u
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
LOG=logs/R1
Q=$LOG/queue_B.log
while [ ! -f $LOG/queue_A.done ]; do sleep 30; done
run() { echo "=== $(date '+%F %T') $*" | tee -a $Q; "$@" >> $LOG/$STEP.log 2>&1 || echo "!!! FAILED $*" | tee -a $Q; }
EVA=eva_vit_g_blip2opt; CLIP=clip_vit_l_llava; QW=qwen2vl_vit
ENC16="enc:$EVA:16:s0,enc:$CLIP:16:s0,enc:$QW:16:s0"
E2E16="e2e:blip2opt:16:s0,e2e:llava:16:s0,e2e:qwen2vl:16:s0"
SURENC="surenc:$EVA:16:s0,surenc:$CLIP:16:s0,surenc:$QW:16:s0"
SURE2E="sure2e:blip2opt:16:s0,sure2e:llava:16:s0,sure2e:qwen2vl:16:s0"
RANDK="randk:none:16:s2,randk:none:16:s3"
# ---- E0: smoke test of the new target (writes the first 3 E images; the full run resumes from them)
STEP=evalE_internvl25
run $PY scripts/rev/run_margin_rev.py --target internvl25 --dataset earthvqa --set E --limit 3
run $PY scripts/rev/run_eval_rev.py --target internvl25 --spec "earthvqa:E@3:clean,rand:16,$ENC16"
echo "=== $(date '+%F %T') E0 smoke done" | tee -a $Q
# ---- C
STEP=attack_C
for s in $EVA $CLIP $QW; do run $PY scripts/rev/run_attack_rev.py --kind encmi --source $s; done
for s in $CLIP+$QW $EVA+$QW $EVA+$CLIP; do run $PY scripts/rev/run_attack_rev.py --kind ensmi --source $s; done
# ---- B
STEP=attack_B
for s in blip2opt llava qwen2vl; do run $PY scripts/rev/run_attack_rev.py --kind e2er --source $s; done
E2ER="e2er:blip2opt:16:s1,e2er:llava:16:s1,e2er:qwen2vl:16:s1"
ENCMI="encmi:$EVA:16:s0,encmi:$CLIP:16:s0,encmi:$QW:16:s0"
ENSMI="ensmi:$CLIP+$QW:16:s0,ensmi:$EVA+$QW:16:s0,ensmi:$EVA+$CLIP:16:s0"
DESIGN="clean,rand:16,$E2E16"
SPEC="earthvqa:E_sub300:$E2ER,$ENCMI,$ENSMI;earthvqa:E_sub300#yesno_design:$DESIGN"
for t in instructblip blip2opt blip2t5 qwen2vl llava minigptv2; do
  STEP=evalBC_$t; run $PY scripts/rev/run_eval_rev.py --target $t --verify 12 --spec "$SPEC"
done
# ---- E: InternVL2.5-8B, same conditions as the frozen targets (C for the selections, E for the tests)
STEP=evalE_internvl25
run $PY scripts/rev/run_margin_rev.py --target internvl25 --dataset earthvqa --set C
run $PY scripts/rev/run_margin_rev.py --target internvl25 --dataset earthvqa --set E
run $PY scripts/rev/run_margin_rev.py --target internvl25 --dataset rsvqa_lr --set E --limit 300
SPECE="earthvqa:E:clean,rand:16,$ENC16,$E2E16;earthvqa:C:clean,rand:16,$ENC16;earthvqa:C_sub150:$E2E16"
SPECE="$SPECE;earthvqa:E_sub600:$SURENC,$RANDK;earthvqa:E_sub300:$SURE2E,$E2ER,$ENCMI,$ENSMI"
SPECE="$SPECE;rsvqa_lr:E@300:clean,rand:16,$ENC16,$SURENC"
run $PY scripts/rev/run_eval_rev.py --target internvl25 --spec "$SPECE"
# ---- D
SPECD="earthvqa:E_sub300:clean,rand:16,$ENC16,$SURENC"
for t in qwen2vl_r224 qwen2vl_r672; do
  STEP=evalD_$t; run $PY scripts/rev/run_eval_rev.py --target $t --spec "$SPECD"
done
echo "=== $(date '+%F %T') stages B-E finished" | tee -a $Q
echo DONE > $LOG/queue_B.done
