#!/bin/bash
# S16 formal C phase: C1 -> C2 -> validator (docs/S16_handoff.md section 3.1-3.2). Resumable: rerun this script.
# Stops before the human freeze step (section 3.3).
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
mkdir -p logs/C
for f in driver attack eval_llava eval_instructblip eval_blip2opt eval_blip2t5 eval_minigptv2 eval_qwen2vl gram margin \
         features features_train_qwen rho eps_star c_phase validate; do touch logs/C/$f.log; done
{
  echo "=== $(date '+%F %T') RUN_C_PHASE start (code: S16 F10)"
  bash scripts/pipeline_c.sh c1 && bash scripts/pipeline_c.sh c2 && \
    /home/llm123/paper/LVLM/venv/bin/python scripts/validate_results.py --phase C > logs/C/validate.log 2>&1
  rc=$?
  tail -5 logs/C/validate.log
  echo "ALL PIPE_DONE rc=$rc $(date '+%F %T')"
} >> logs/C/driver.log 2>&1
