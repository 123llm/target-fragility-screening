# R3a: prompt check of the two remote sensing VLMs with their authors VQA suffix (calibration images only).
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
for t in earthdial_sw geochat_sw; do
  echo "=== $(date "+%F %T") $t C@100 clean" >> logs/R3/queue.log
  $PY scripts/rev/run_eval_rev.py --target $t --spec "earthvqa:C@100:clean" >> logs/R3/$t.log 2>&1
  echo "=== rc=$?" >> logs/R3/queue.log
done
echo "=== R3a_DONE $(date "+%F %T")" >> logs/R3/queue.log
