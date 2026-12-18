"""F13 check: MiniGPT-v2 pad_token_id fix. (1) regenerate every stored E_sub400 secondary-kind row of the first
image(s) and require identical raw text, except that the old code could leave a literal '<pad>' (id 32000
emitted at the final step, never embedded) which the fix removes -- the parsed prediction must still be identical; (2) run the image whose batch crashed (3rd E_sub400 image, 3165.png) without error.
Prints only counts (no answers). Writes nothing under results/."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import pipeline as P
from PIL import Image
from models import lvlm
import run_eval as R

KINDS = ["integer", "area_interval", "rural_urban"]
m = lvlm.load("minigptv2")
inner = m.model.llama_model.get_base_model()
print("pad_token_id", inner.generation_config.pad_token_id, "vocab", inner.config.vocab_size)
rows = [json.loads(l) for l in (P.RES / "eval" / "minigptv2.jsonl").read_text().splitlines()]
stored = [r for r in rows if r["kind"] in KINDS]
same = diff = pad_only = 0
for r in stored:
    its = R.items(r["dataset"], r["image"], r["kind"])
    assert [x[0] for x in its] == r["qids"]
    img = Image.fromarray(P.load_condition(r["dataset"], r["image"], r["condition"]))
    raw = []
    for s in range(0, len(its), R.BATCH):
        raw += m.generate(img, [x[1] for x in its[s:s + R.BATCH]], r["kind"])
    old = [a.replace("<pad>", "") for a in r["raw"]]
    same += raw == r["raw"]
    pad_only += raw != r["raw"] and raw == old and [R.ps.parse(r["kind"], a) for a in raw] == r["pred"]
    diff += raw != old
print(f"stored rows regenerated: {len(stored)}  identical: {same}  '<pad>'-artifact only (pred identical): {pad_only}  "
      f"different: {diff}")
key = P.images("earthvqa", "E_sub400")[2]
conds = ["clean", "enc:eva_vit_g_blip2opt:16:s0", "enc:clip_vit_l_llava:16:s0", "enc:qwen2vl_vit:16:s0"]
t0, n = time.time(), 0
for c in conds:
    img = Image.fromarray(P.load_condition("earthvqa", key, c))
    for k in KINDS:
        its = R.items("earthvqa", key, k)
        for s in range(0, len(its), R.BATCH):
            n += len(m.generate(img, [x[1] for x in its[s:s + R.BATCH]], k))
print(f"crash image {key}: {n} answers generated without error in {time.time()-t0:.1f}s")
print("PASS" if diff == 0 and stored else "FAIL")
