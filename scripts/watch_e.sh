#!/bin/bash
# E-phase health watcher (one-shot): silent while healthy, exits on the first anomaly or at the end.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
exec bash scripts/watch_until_event.sh logs/E/driver.log logs/E/attack.log logs/E/eval_llava.log logs/E/eval_instructblip.log   logs/E/eval_blip2opt.log logs/E/eval_blip2t5.log logs/E/eval_minigptv2.log logs/E/eval_qwen2vl.log   logs/E/eval_llava_fp16.log logs/E/eval_blip2opt_nf4.log logs/E/gram.log logs/E/margin.log logs/E/features.log   logs/E/rho.log logs/E/e_phase.log logs/E/validate.log
