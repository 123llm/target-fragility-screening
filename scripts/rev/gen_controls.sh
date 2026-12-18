#!/bin/bash
# R1 controls: IAAFT surrogates of the archived eps=16 attacks and two extra random-sign seeds. Resumable.
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
N=${N:-3}
for i in $(seq 0 $((N-1))); do
  ( $PY scripts/rev/make_controls.py --dataset earthvqa --set E_sub600 --what surenc,sure2e,randk --eps 16 --shard $i/$N \
      && $PY scripts/rev/make_controls.py --dataset rsvqa_lr --set E --what surenc --eps 16 --shard $i/$N ) > logs/R1/controls_$i.log 2>&1 &
done
wait
echo ALL_DONE > logs/R1/controls.done
