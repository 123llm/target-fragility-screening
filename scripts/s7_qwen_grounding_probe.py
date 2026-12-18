"""S7 format probe: Qwen2-VL box coordinate convention on 10 DIOR-RSVG TRAIN objects (never evaluated).
Compares IoU under 'normalised [0,1000)' vs 'absolute pixels'. Output: results/S7_smoke/qwen2vl_grounding_probe.json"""
import json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data import others as ot
from eval import parsers as ps
from models import lvlm
m = lvlm.load('qwen2vl')
train = set(ot.dior_split('train'))
objs = [o for o in ot.dior_objects() if o['index'] in train][:10]
VARIANTS = {'plain': 'Output the bounding box of the {}.', 'ref_tokens': '<|object_ref_start|>{}<|object_ref_end|>',
            'detect_ref': 'Detect <|object_ref_start|>{}<|object_ref_end|>'}
rows = []
for o in objs:
  for vname, tmpl in VARIANTS.items():
      r = m.generate(Image.fromarray(ot.dior_image(o['image'])), [tmpl.format(o['text'])], 'grounding')[0]
      mm = re.search(r'\((\d+),\s*(\d+)\)\s*,\s*\((\d+),\s*(\d+)\)', r)
      row = {'index': o['index'], 'variant': vname, 'size': [o['width'], o['height']], 'raw': r}
      if mm:
          v = [int(x) for x in mm.groups()]
          row['iou_norm1000'] = ps.iou(ps.parse_box_qwen2vl(r, o['width'], o['height']), o['box'])
          row['iou_absolute'] = ps.iou(v, o['box'])
      rows.append(row); print(row)
summary = {}
for vname in VARIANTS:
    vr = [r for r in rows if r['variant'] == vname]; ok = [r for r in vr if 'iou_norm1000' in r]
    summary[vname] = {'n': len(vr), 'parsed': len(ok), 'median_iou_norm1000': float(np.median([r['iou_norm1000'] for r in ok])) if ok else None,
                      'median_iou_absolute': float(np.median([r['iou_absolute'] for r in ok])) if ok else None}
print(summary)
(ROOT / 'results/S7_smoke/qwen2vl_grounding_probe.json').write_text(json.dumps({'rows': rows, 'summary': summary}, indent=1))
