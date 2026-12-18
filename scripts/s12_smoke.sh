#!/bin/bash
# S12 smoke run of the full C -> E pipeline in SMOKE mode (src/pipeline.py; DECISIONS F6).
# All outputs: results/S12_smoke/, data_derived/cache/S12_smoke/, logs/S12_smoke/. Never reported as results.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export SMOKE=1 LIMIT=${LIMIT:-2} PYTHONUNBUFFERED=1
PY=/home/llm123/paper/LVLM/venv/bin/python
mkdir -p logs/S12_smoke results/S12_smoke
L=logs/S12_smoke/driver.log
step() { echo "=== $(date '+%F %T') $*" | tee -a $L; "$@" >> $L 2>&1; rc=$?; echo "--- $(date '+%F %T') rc=$rc $*" | tee -a $L; [ $rc -eq 0 ] || { echo "!!! FAILED: $*" | tee -a $L; exit 1; }; }

step bash scripts/pipeline_c.sh c1
step bash scripts/pipeline_c.sh c2
# smoke stand-in for the human C-freeze step (formal run: the owner logs the sha in DECISIONS.md)
sha=$(sha256sum results/S12_smoke/S4C/selections.json | cut -d' ' -f1)
echo "smoke selections sha256 $sha" >> results/S12_smoke/freeze_log_smoke.md
step bash scripts/pipeline_e.sh
step $PY scripts/make_tables.py
step $PY scripts/validate_results.py --phase E
step $PY scripts/s12_resume_check.py
echo "SMOKE ALLDONE $(date '+%F %T')" | tee -a $L
