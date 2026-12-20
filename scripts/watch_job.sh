#!/bin/bash
# Health watcher for a running job (one event line per finding; used by the agent's Monitor).
#   bash scripts/watch_job.sh <log1> [<log2> ...]
# Emits: stage/result lines and error signatures from the logs; VRAM near full with low power (sysmem
# fallback); no python job alive; a log quiet for > STALL_MIN minutes.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
STALL_MIN=${STALL_MIN:-20}
VRAM_SUSTAIN=${VRAM_SUSTAIN:-4}   # consecutive 30-s samples
declare -A seen
for f in "$@"; do seen[$f]=$(wc -l < "$f" 2>/dev/null || echo 0); done
last_change=$(date +%s); warned_vram=0; warned_stall=0
while true; do
  for f in "$@"; do
    n=$(wc -l < "$f" 2>/dev/null || echo 0)
    if [ "$n" -gt "${seen[$f]}" ]; then
      tail -n +$((${seen[$f]} + 1)) "$f" | head -n $((n - ${seen[$f]})) |
        grep -E "^(s3_|gram_vs_iter|random|PASS|FAIL|===|---|ALL|SMOKE)|Traceback|Error|error:|OutOfMemory|Killed|FAILED|nan" |
        cut -c1-300 | sed "s|^|[$(basename "$f")] |"
      seen[$f]=$n; last_change=$(date +%s); warned_stall=0
    fi
  done
  read -r used power < <(nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader,nounits | tr -d ',' )
  # sustained only: a full cache plus a brief power dip between images (e.g. exact Gram) is normal
  if [ "${used%.*}" -gt 15300 ] && [ "${power%.*}" -lt 120 ]; then
    lowp=$((${lowp:-0} + 1))
    [ $lowp -ge $VRAM_SUSTAIN ] && [ $warned_vram -eq 0 ] && { echo "WARN VRAM ${used} MiB at ${power} W for ${lowp} samples: likely sysmem fallback (spill to host RAM)"; warned_vram=1; }
  else
    lowp=0; warned_vram=0
  fi
  if ! pgrep -f "venv/bin/python (tests|scripts)/|s12_smoke.sh|pipeline_[ce].sh" > /dev/null; then
    misses=$((${misses:-0} + 1))       # two consecutive misses: short gaps between pipeline steps are normal
    if [ $misses -ge 2 ]; then
      echo "NO JOB RUNNING ($(date +%T)); last log lines:"; for f in "$@"; do tail -n 2 "$f" 2>/dev/null | cut -c1-300; done
      exit 0
    fi
  else
    misses=0
  fi
  if [ $(( $(date +%s) - last_change )) -gt $((STALL_MIN * 60)) ] && [ $warned_stall -eq 0 ]; then
    echo "STALL: no new log line for ${STALL_MIN} min ($(date +%T)), GPU ${used} MiB ${power} W"; warned_stall=1
  fi
  sleep 30
done
