#!/bin/bash
# S7: smoke test of all six LVLMs (sequential; one model resident at a time)
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
for m in llava blip2opt blip2t5 instructblip qwen2vl minigptv2; do
  /home/llm123/paper/LVLM/venv/bin/python scripts/s7_smoke.py $m > logs/S7/$m.log 2>&1 || echo "FAILED $m"
done
echo ALLDONE
