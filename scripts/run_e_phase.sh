#!/bin/bash
# S16 formal E phase (docs/S16_handoff.md section 3.4), F7 reductions lifted per DECISIONS F12:
# A-e2e and F1 Gram on the full E set. Resumable: rerun this script.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export E2E_SET=E GRAM_SET=E
mkdir -p logs/E
for f in driver attack eval_llava eval_instructblip eval_blip2opt eval_blip2t5 eval_minigptv2 eval_qwen2vl          eval_llava_fp16 eval_blip2opt_nf4 gram margin features rho e_phase validate; do touch logs/E/$f.log; done
{
  echo "=== $(date '+%F %T') RUN_E_PHASE start (code: S16 F10; sets per F12: E2E_SET=$E2E_SET GRAM_SET=$GRAM_SET)"
  bash scripts/pipeline_e.sh &&     /home/llm123/paper/LVLM/venv/bin/python scripts/validate_results.py --phase E > logs/E/validate.log 2>&1
  rc=$?
  tail -5 logs/E/validate.log
  echo "ALL PIPE_DONE rc=$rc $(date '+%F %T')"
} >> logs/E/driver.log 2>&1
