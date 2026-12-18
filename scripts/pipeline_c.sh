#!/bin/bash
# C-phase (calibration) of the pre-registered study, in the order of configs/preregistration.yaml.
#   bash scripts/pipeline_c.sh c1     EarthVQA eps grid on C / C_sub150 (+ predictors on C)  -> results/S4C/eps_star.json
#   bash scripts/pipeline_c.sh c2     RSVQA-LR C at eps*, 4 ; then the write-once results/S4C/selections.json
# Every step is resumable: after an interruption re-run the same command.
set -u
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
LOG=logs/C; [ "${SMOKE:-}" = 1 ] && LOG=logs/S12_smoke/C
SELDIR=$($PY -c "import sys; sys.path.insert(0,'src'); import pipeline as P; print(P.SELECTIONS.parent)")
mkdir -p "$LOG"
GRID=1,2,4,8,12,16
TOWERS="eva_vit_g_blip2opt clip_vit_l_llava qwen2vl_vit"
E2E="blip2opt llava qwen2vl"
TARGETS="llava instructblip blip2opt blip2t5 minigptv2 qwen2vl"
LIMIT=${LIMIT:-}                      # smoke runs only (S12): LIMIT=2 bash scripts/pipeline_c.sh c1
LIM=${LIMIT:+--limit $LIMIT}

run() { echo "=== $(date '+%F %T') $*"; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }

conds() {  # $1 eps list, $2 attack kinds ("enc", "e2e"), $3 seed  -> comma-separated condition list
  local out="clean" e k s
  for e in ${1//,/ }; do
    out="$out,rand:$e"
    for k in $2; do
      if [ "$k" = enc ]; then for s in $TOWERS; do out="$out,enc:$s:$e:s$3"; done; fi
      if [ "$k" = e2e ]; then for s in $E2E; do out="$out,e2e:$s:$e:s$3"; done; fi
    done
  done
  echo "$out"
}
rand_conds() { local out="" e; for e in ${1//,/ }; do out="$out${out:+,}rand:$e"; done; echo "$out"; }

$PY scripts/check_data_immutable.py --verify || exit 1
case "${1:-}" in
c1)
  [ -f data_derived/cache/S3/features_qwen2vl_vit_Train.pt ] || \
    run $PY scripts/s3_features.py qwen2vl_vit Train >> "$LOG/features_train_qwen.log" 2>&1
  run $PY scripts/run_attack.py --attack rand --dataset earthvqa --set C --eps $GRID $LIM >> "$LOG/attack.log" 2>&1
  for s in $TOWERS; do
    run $PY scripts/run_attack.py --attack enc --source $s --dataset earthvqa --set C --eps $GRID $LIM >> "$LOG/attack.log" 2>&1
  done
  for s in $E2E; do
    run $PY scripts/run_attack.py --attack e2e --source $s --dataset earthvqa --set C_sub150 --eps $GRID $LIM >> "$LOG/attack.log" 2>&1
  done
  for s in $E2E; do   # strength audit (reported, never used to select): PGD-100 vs PGD-20 at 4/255 on C[0:50]
    run $PY scripts/run_attack.py --attack e2e --source $s --dataset earthvqa --set C_sub150 --eps 4 --steps 100 --limit ${LIMIT:-50} >> "$LOG/attack.log" 2>&1
  done
  for t in $TARGETS; do
    run $PY scripts/run_eval.py --target $t --dataset earthvqa --set C --conditions "$(conds $GRID enc 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
    run $PY scripts/run_eval.py --target $t --dataset earthvqa --set C_sub150 --conditions "$(conds $GRID e2e 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
    run $PY scripts/run_margin.py --target $t --dataset earthvqa --set C $LIM >> "$LOG/margin.log" 2>&1
  done
  for s in $E2E; do  # strength audit read-out: white-box flip of the source on its own design questions
    run $PY scripts/run_eval.py --target $s --dataset earthvqa --set C_sub150 --kinds yesno,yesno_design --conditions "clean,e2e:$s:4:s0,e2e:$s:4:s0:k100" --limit ${LIMIT:-50} >> "$LOG/eval_$s.log" 2>&1
  done
  run $PY scripts/run_features.py --dataset earthvqa --set C --conditions "$(rand_conds $GRID)" $LIM >> "$LOG/features.log" 2>&1
  for s in $TOWERS; do
    run $PY scripts/run_gram.py --tower $s --dataset earthvqa --set C_sub150 $LIM >> "$LOG/gram.log" 2>&1
  done
  # F2 coupling (secondary; EVA <-> CLIP, C[0:100]) from the EVA / CLIP Gram eigenpairs cached above
  run $PY scripts/run_rho.py --dataset earthvqa --set C_sub100 $LIM >> "$LOG/rho.log" 2>&1
  run $PY scripts/c_phase.py --eps-only | tee "$LOG/eps_star.log"
  ;;
c2)
  EPS=$($PY -c "import json;print(json.load(open('$SELDIR/eps_star.json'))['eps_star'])")
  LV=$(printf '%s\n' "$EPS" 4 | sort -nu | paste -sd, -)
  run $PY scripts/run_attack.py --attack rand --dataset rsvqa_lr --set C --eps $LV $LIM >> "$LOG/attack.log" 2>&1
  for s in $TOWERS; do
    run $PY scripts/run_attack.py --attack enc --source $s --dataset rsvqa_lr --set C --eps $LV $LIM >> "$LOG/attack.log" 2>&1
  done
  for t in $TARGETS; do
    run $PY scripts/run_eval.py --target $t --dataset rsvqa_lr --set C --conditions "$(conds $LV enc 0)" $LIM >> "$LOG/eval_$t.log" 2>&1
    run $PY scripts/run_margin.py --target $t --dataset rsvqa_lr --set C $LIM >> "$LOG/margin.log" 2>&1
  done
  run $PY scripts/run_features.py --dataset rsvqa_lr --set C --conditions "$(rand_conds $LV)" $LIM >> "$LOG/features.log" 2>&1
  for s in $TOWERS; do
    run $PY scripts/run_gram.py --tower $s --dataset rsvqa_lr --set C $LIM >> "$LOG/gram.log" 2>&1
  done
  run $PY scripts/c_phase.py | tee "$LOG/c_phase.log"
  echo "NEXT: log the selections sha256 printed above in DECISIONS.md, then run scripts/pipeline_e.sh"
  ;;
*)
  echo "usage: $0 c1|c2"
  exit 2
  ;;
esac
$PY scripts/check_data_immutable.py --verify || exit 1
