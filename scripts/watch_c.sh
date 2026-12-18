#!/bin/bash
# C-phase health watcher (one-shot): silent while healthy, exits on the first anomaly or at the end.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
exec bash scripts/watch_until_event.sh logs/C/driver.log logs/C/attack.log logs/C/eval_llava.log logs/C/eval_instructblip.log \
  logs/C/eval_blip2opt.log logs/C/eval_blip2t5.log logs/C/eval_minigptv2.log logs/C/eval_qwen2vl.log logs/C/gram.log \
  logs/C/margin.log logs/C/features.log logs/C/features_train_qwen.log logs/C/rho.log logs/C/eps_star.log \
  logs/C/c_phase.log logs/C/validate.log
