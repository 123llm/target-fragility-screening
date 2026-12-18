#!/bin/bash
# E-phase status snapshot: processes, GPU, memory, last line of each non-empty log, stage starts, failures.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
date '+%F %T'
pgrep -af "venv/bin/python scripts/|pipeline_e.sh|run_e_phase.sh|watch_job.sh" | grep -v pgrep | cut -c1-150
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
free -g | head -2
echo "--- last stage starts"; grep -hE "^===" logs/E/*.log | cut -c1-190 | sort | tail -6
echo "--- logs"
for f in logs/E/*.log; do
  n=$(wc -l < "$f"); [ "$n" -gt 0 ] && echo "$f ($n) last: $(tail -n 1 "$f" | cut -c1-120)"
done
echo "--- failures"; grep -hE "!!!|Traceback" logs/E/*.log | head -5 || true
