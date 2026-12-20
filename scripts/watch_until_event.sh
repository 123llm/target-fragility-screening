#!/bin/bash
# Silent while a pipeline is healthy; exits (one notification for the agent) on the first anomaly or at the end.
#   bash scripts/watch_until_event.sh <driver.log> <log> ...
# Anomalies: Traceback / Error / OOM / Killed / FAILED (from watch_job.sh), sysmem-fallback WARN, STALL, NO JOB RUNNING.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
ev=$(mktemp -p logs watch.XXXX)
bash scripts/watch_job.sh "$@" > "$ev" 2>&1 &
wpid=$!
pat='Traceback|Error|error:|OutOfMemory|Killed|FAILED|WARN|STALL|NO JOB|PIPE_DONE'
until grep -qE "$pat" "$ev"; do sleep 60; done
sleep 5
kill $wpid 2>/dev/null
echo "--- event ($(date '+%F %T')):"; grep -E "$pat" "$ev" | head -20
echo "--- last stage lines:"; grep "^\[.*\] ===" "$ev" | tail -3
rm -f "$ev"
