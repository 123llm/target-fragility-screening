#!/bin/bash
# R1 stage A: the six targets on the strength-matched surrogates and on two extra random-sign seeds.
# One model resident at a time (15 GB host RAM). Resumable: re-run the same command.
set -u
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
LOG=logs/R1
while [ ! -f $LOG/controls.done ]; do sleep 20; done
SURENC="surenc:eva_vit_g_blip2opt:16:s0,surenc:clip_vit_l_llava:16:s0,surenc:qwen2vl_vit:16:s0"
SURE2E="sure2e:blip2opt:16:s0,sure2e:llava:16:s0,sure2e:qwen2vl:16:s0"
RANDK="randk:none:16:s2,randk:none:16:s3"
SPEC="earthvqa:E_sub600:$SURENC,$RANDK;earthvqa:E_sub300:$SURE2E;rsvqa_lr:E@300:$SURENC"
for t in ${TARGETS:-instructblip blip2opt blip2t5 qwen2vl llava minigptv2}; do
  echo "=== $(date '+%F %T') stage A $t" | tee -a $LOG/queue_A.log
  $PY scripts/rev/run_eval_rev.py --target $t --verify 12 --spec "$SPEC" >> $LOG/evalA_$t.log 2>&1 \
    || echo "!!! FAILED stage A $t" | tee -a $LOG/queue_A.log
done
echo "=== $(date '+%F %T') stage A finished" | tee -a $LOG/queue_A.log
echo DONE > $LOG/queue_A.done
