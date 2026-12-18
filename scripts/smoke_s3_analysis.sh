#!/bin/bash
# Code-path smoke test of s3_probe_analysis.py with FAKE rows (random outcomes)
# for the images that already have a Gram file. Writes only to /tmp.
set -euo pipefail
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
export PYTHONWARNINGS=ignore
$PY - <<'EOF'
import json, random, pathlib
base = json.loads(open('/tmp/s3_smoke/rows.jsonl').read().splitlines()[-1])
imgs = [p.stem + '.png' for p in pathlib.Path('data_derived/cache/S3/gram/eva_vit_g_blip2opt').glob('*.pt')]
random.seed(0)
with open('/tmp/s3_smoke/fake_rows.jsonl', 'w') as fh:
    for im in imgs:
        r = dict(base, image=im)
        for k in list(r):
            if isinstance(r[k], float):
                r[k] *= random.uniform(0.5, 1.5)
        fh.write(json.dumps(r) + '\n')
print('fake rows', len(imgs))
EOF
S3_ROWS=/tmp/s3_smoke/fake_rows.jsonl S3_ANALYSIS_OUT=/tmp/s3_smoke/analysis.json \
  $PY scripts/s3_probe_analysis.py | tail -25
