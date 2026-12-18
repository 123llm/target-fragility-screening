"""S7 format probe: MiniGPT-v2 [refer] output on 4 DIOR-RSVG TRAIN objects (never evaluated).
Compares the official eval_ref.py wording with the expression as-is vs lower-cased.
Output: results/S7_smoke/minigptv2_grounding_probe.json
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import others as ot  # noqa: E402
from eval import parsers as ps  # noqa: E402
from models import lvlm  # noqa: E402

m = lvlm.load("minigptv2")
train = set(ot.dior_split("train"))
objs = [o for o in ot.dior_objects() if o["index"] in train][:4]
rows = []
for o in objs:
    img = Image.fromarray(ot.dior_image(o["image"]))
    for variant, text in (("as_is", o["text"]), ("lower", o["text"].lower())):
        r = m.generate(img, [f"[refer] give me the location of {text}"], "grounding", raw=True)[0]
        box = ps.parse_box_minigptv2(r, o["width"], o["height"])
        rows.append({"index": o["index"], "variant": variant, "raw": r, "box": box,
                     "iou": ps.iou(box, o["box"]) if box else None})
        print(rows[-1])
(ROOT / "results" / "S7_smoke" / "minigptv2_grounding_probe.json").write_text(json.dumps(rows, indent=1))
