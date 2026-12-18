#!/bin/bash
# CPU smoke test of the transfer probe + analysis code paths (1 image, 2 PGD steps).
# Writes only to /tmp; never touches results/.
set -euo pipefail
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore S3_DEVICE=cpu S3_STEPS=2 \
       S3_OUT=/tmp/s3_smoke/rows.jsonl S3_ADV=/tmp/s3_smoke/adv
rm -rf /tmp/s3_smoke && mkdir -p /tmp/s3_smoke
$PY scripts/s3_transfer_probe.py eva_vit_g_blip2opt 1
$PY -c "import json;r=[json.loads(l) for l in open('/tmp/s3_smoke/rows.jsonl')];print(len(r));print(json.dumps(r[-1],indent=1))"
ls -la /tmp/s3_smoke/adv/eva_vit_g_blip2opt/eps8/*
