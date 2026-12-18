#!/bin/bash
# One-shot status of the running C phase (processes, GPU, per-log last stage line).
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
date "+%F %T"
ps aux | grep -E "venv/bin/python|pipeline_c|watch_" | grep -v grep | awk '{printf "%s %s%% cpu %s MB rss: ", $2, $3, int($6/1024); for(i=11;i<=NF && i<=16;i++) printf "%s ", $i; print ""}'
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
for f in logs/C/*.log; do
  n=$(wc -l < "$f")
  if [ "$n" -gt 0 ]; then echo "$f ($n lines) last: $(tail -1 "$f" | cut -c1-140)"; fi
done
free -g | head -2
