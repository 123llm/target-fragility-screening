#!/bin/bash
# one-shot: wait for the first Qwen A-enc image (or an error) in the C attack log
f=/home/llm123/paper/LVLM/TPAMI_AF_Transferability/logs/C/attack.log
until grep -qE "enc:qwen2vl_vit earthvqa|Traceback|FAILED|Killed" "$f"; do sleep 10; done
tail -3 "$f" | cut -c1-200; free -g | head -2
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
