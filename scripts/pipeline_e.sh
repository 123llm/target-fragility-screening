#!/bin/bash
# E-phase (evaluation) of the pre-registered study. Refuses to start unless the C-phase selections are
# frozen AND their sha256 is logged in DECISIONS.md (src/pipeline.py require_c_freeze, checked by every
# E-set script as well). Resumable: re-run the same command after an interruption.
#   bash scripts/pipeline_e.sh            all E-phase stages, then scripts/e_phase.py
# Budget-overrun rule (preregistration budget_gpu_hours.overrun_rule; S12-measured rates, DECISIONS F7):
# step 1 (A-e2e on E[0:600]) fires under every eps*; step 2 (F1 Gram on E[0:600]) fires iff eps* != 4.
# The defaults below implement it; overriding E2E_SET / GRAM_SET requires a new DECISIONS entry.
set -u
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
LOG=logs/E; [ "${SMOKE:-}" = 1 ] && LOG=logs/S12_smoke/E
SELDIR=$($PY -c "import sys; sys.path.insert(0,'src'); import pipeline as P; print(P.SELECTIONS.parent)")
mkdir -p "$LOG"
TOWERS="eva_vit_g_blip2opt clip_vit_l_llava qwen2vl_vit"
E2E="blip2opt llava qwen2vl"
TARGETS="llava instructblip blip2opt blip2t5 minigptv2 qwen2vl"
E2E_SET=${E2E_SET:-E_sub600}
LIMIT=${LIMIT:-}
LIM=${LIMIT:+--limit $LIMIT}
run() { echo "=== $(date '+%F %T') $*"; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }

$PY -c "import sys; sys.path.insert(0,'src'); import pipeline as P; print('C-freeze OK', P.require_c_freeze())" || exit 1
$PY scripts/check_data_immutable.py --verify || exit 1
EPS=$($PY -c "import json;print(json.load(open('$SELDIR/selections.json'))['eps_star'])")
LV=$(printf '%s\n' "$EPS" 4 | sort -nu | paste -sd, -)
if [ "$EPS" = 4 ]; then GRAM_SET=${GRAM_SET:-E}; else GRAM_SET=${GRAM_SET:-E_sub600}; fi
echo "eps*=$EPS LV=$LV E2E_SET=$E2E_SET GRAM_SET=$GRAM_SET"

join() { local IFS=,; echo "$*"; }
enc_c() { local o=() e s; for e in ${1//,/ }; do for s in $TOWERS; do o+=("enc:$s:$e:s$2"); done; done; join "${o[@]}"; }
e2e_c() { local o=() e s; for e in ${1//,/ }; do for s in $E2E; do o+=("e2e:$s:$e:s0"); done; done; join "${o[@]}"; }
rnd_c() { local o=() e; for e in ${1//,/ }; do o+=("rand:$e"); done; join "${o[@]}"; }

# ---- perturbations
run $PY scripts/run_attack.py --attack rand --dataset earthvqa --set E --eps $LV $LIM >> "$LOG/attack.log" 2>&1
for s in $TOWERS; do
  run $PY scripts/run_attack.py --attack enc --source $s --dataset earthvqa --set E --eps $LV $LIM >> "$LOG/attack.log" 2>&1
  run $PY scripts/run_attack.py --attack enc --source $s --dataset earthvqa --set E_sub300 --eps $EPS --seed 1 $LIM >> "$LOG/attack.log" 2>&1
done
for s in $E2E; do
  run $PY scripts/run_attack.py --attack e2e --source $s --dataset earthvqa --set $E2E_SET --eps $LV $LIM >> "$LOG/attack.log" 2>&1
done
for d in rsvqa_lr; do
  run $PY scripts/run_attack.py --attack rand --dataset $d --set E --eps $LV $LIM >> "$LOG/attack.log" 2>&1
  for s in $TOWERS; do run $PY scripts/run_attack.py --attack enc --source $s --dataset $d --set E --eps $LV $LIM >> "$LOG/attack.log" 2>&1; done
done
for d in lhrs rsicd dior; do
  run $PY scripts/run_attack.py --attack rand --dataset $d --set all --eps $EPS $LIM >> "$LOG/attack.log" 2>&1
  for s in $TOWERS; do run $PY scripts/run_attack.py --attack enc --source $s --dataset $d --set all --eps $EPS $LIM >> "$LOG/attack.log" 2>&1; done
done

# ---- target queries
for t in $TARGETS; do
  run $PY scripts/run_eval.py --target $t --dataset earthvqa --set E --conditions "clean,$(rnd_c $LV),$(enc_c $LV 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_eval.py --target $t --dataset earthvqa --set E_sub300 --conditions "$(enc_c $EPS 1)" $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_eval.py --target $t --dataset earthvqa --set $E2E_SET --conditions "$(e2e_c $LV)" $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_eval.py --target $t --dataset earthvqa --set E_sub400 --conditions "clean,$(enc_c $EPS 0)" \
      --kinds integer,area_interval,rural_urban $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_eval.py --target $t --dataset rsvqa_lr --set E --conditions "clean,$(rnd_c $LV),$(enc_c $LV 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_eval.py --target $t --dataset lhrs --set all --conditions "clean,rand:$EPS,$(enc_c $EPS 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
  run $PY scripts/run_margin.py --target $t --dataset earthvqa --set E $LIM >> "$LOG/margin.log" 2>&1
  run $PY scripts/run_margin.py --target $t --dataset rsvqa_lr --set E $LIM >> "$LOG/margin.log" 2>&1
done
for t in llava qwen2vl; do
  run $PY scripts/run_eval.py --target $t --dataset rsicd --set all --conditions "clean,rand:$EPS,$(enc_c $EPS 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
done
for t in qwen2vl minigptv2; do
  run $PY scripts/run_eval.py --target $t --dataset dior --set all --conditions "clean,rand:$EPS,$(enc_c $EPS 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
done
for t in llava_fp16 blip2opt_nf4; do   # precision control (secondary)
  run $PY scripts/run_eval.py --target $t --dataset earthvqa --set E_sub200 --conditions "clean,$(enc_c $EPS 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
done

# ---- predictors / features
run $PY scripts/run_features.py --dataset earthvqa --set E --conditions "$(rnd_c $LV),$(enc_c $LV 0)" $LIM >> "$LOG/features.log" 2>&1
run $PY scripts/run_features.py --dataset rsvqa_lr --set E --conditions "$(rnd_c $LV),$(enc_c $LV 0)" $LIM >> "$LOG/features.log" 2>&1
for s in $TOWERS; do
  run $PY scripts/run_gram.py --tower $s --dataset earthvqa --set $GRAM_SET $LIM >> "$LOG/gram.log" 2>&1
  run $PY scripts/run_gram.py --tower $s --dataset rsvqa_lr --set E $LIM >> "$LOG/gram.log" 2>&1
done
# F2 coupling (secondary; EVA <-> CLIP, E[0:300] is inside GRAM_SET) from the cached Gram eigenpairs
run $PY scripts/run_rho.py --dataset earthvqa --set E_sub300 $LIM >> "$LOG/rho.log" 2>&1

# ---- analysis
run $PY scripts/e_phase.py --e2e-set $E2E_SET --f1-set $GRAM_SET | tee "$LOG/e_phase.log"
$PY scripts/check_data_immutable.py --verify --full || exit 1
