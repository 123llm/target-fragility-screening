#!/bin/bash
# remaining S12 smoke steps after an interruption at make_tables (same as the end of scripts/s12_smoke.sh)
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export SMOKE=1 LIMIT=${LIMIT:-2} PYTHONUNBUFFERED=1
PY=/home/llm123/paper/LVLM/venv/bin/python
L=logs/S12_smoke/driver.log
step() { echo "=== $(date "+%F %T") $*" | tee -a $L; "$@" >> $L 2>&1; rc=$?; echo "--- $(date "+%F %T") rc=$rc $*" | tee -a $L; [ $rc -eq 0 ] || { echo "!!! FAILED: $*" | tee -a $L; exit 1; }; }
step $PY scripts/make_tables.py
step $PY scripts/validate_results.py --phase E
step $PY scripts/s12_resume_check.py
echo "SMOKE ALLDONE $(date "+%F %T")" | tee -a $L
