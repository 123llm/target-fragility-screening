"""S3 end-to-end LVLM probe (go/no-go evidence only; NOT a paper result).

Feeds the uint8 PNGs saved by s3_transfer_probe.py (clean / adv / random, per
source and eps) to a full TARGET LVLM through the model's own HF processor, and
asks every EarthVQA Val Yes/No question of that image (types 'Basic Judging'
and 'Reasoning-based Judging' with Answer in {Yes, No}).

Parsing rule (frozen here): lower-case, strip, take the first alphabetic word;
'yes' -> Yes, 'no' -> No, anything else -> INVALID.
Per (image, condition) we store every parsed answer so that all image-level
metrics (clean accuracy, flip-to-wrong rate among clean-correct questions,
invalid rate) are recomputable later.

Targets:
  llava    : llava-1.5-7b-hf, 4-bit NF4 (the deployment in readme/README.md)
  blip2opt : blip2-opt-2.7b, fp16
Usage: python scripts/s3_lvlm_probe.py <target> <source> <n_images>
Appends to results/S3/lvlm_probe_rows.jsonl (resumable).
"""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.earthvqa import image_dir, load_qa  # noqa: E402
from s3_gram import image_slice  # noqa: E402

MODELS = Path("/home/llm123/paper/LVLM/models")
ADV = Path(os.environ.get("S3_ADV", ROOT / "data_derived" / "cache" / "S3" / "adv"))
OUT = Path(os.environ.get("S3_LVLM_OUT", ROOT / "results" / "S3" / "lvlm_probe_rows.jsonl"))
EPS_8BIT = (4, 8)
MAX_NEW = 4
BATCH = int(os.environ.get("S3_LVLM_BATCH", 8))


def parse_yn(text: str) -> str:
    m = re.search(r"[a-zA-Z]+", text)
    w = m.group(0).lower() if m else ""
    return {"yes": "Yes", "no": "No"}.get(w, "INVALID")


class Llava:
    def __init__(self):
        from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration
        path = MODELS / "llava-1.5-7b-hf"
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4")
        self.model = LlavaForConditionalGeneration.from_pretrained(
            path, quantization_config=q, device_map="cuda:0").eval()
        self.config = {"model": "llava-1.5-7b-hf", "quant": "bnb-4bit-nf4", "compute": "fp16"}

    def ask(self, img, questions):
        texts = []
        for q in questions:
            conv = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f"{q} Answer with yes or no."}]}]
            texts.append(self.proc.apply_chat_template(conv, add_generation_prompt=True))
        inp = self.proc(images=[img] * len(texts), text=texts, return_tensors="pt",
                        padding=True).to("cuda:0", torch.float16)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)


class Blip2Opt:
    def __init__(self):
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        path = MODELS / "blip2-opt-2.7b"
        self.proc = Blip2Processor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            path, dtype=torch.float16, device_map="cuda:0").eval()
        self.config = {"model": "blip2-opt-2.7b", "quant": "none", "compute": "fp16"}

    def ask(self, img, questions):
        texts = [f"Question: {q} Answer:" for q in questions]
        inp = self.proc(images=[img] * len(texts), text=texts, return_tensors="pt",
                        padding=True).to("cuda:0", torch.float16)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
        dec = self.proc.batch_decode(out, skip_special_tokens=True)
        return [d.split("Answer:", 1)[1] if "Answer:" in d else d for d in dec]


TARGETS = {"llava": Llava, "blip2opt": Blip2Opt}


def main():
    tgt, src, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["target"], r["source"], r["image"], r["condition"]))
    qa = load_qa("Val")
    model = TARGETS[tgt]()
    for i, name in enumerate(image_slice(n)):
        conds = {"clean": image_dir("Val") / name}
        for e in EPS_8BIT:
            for kind in ("adv", "rand"):
                conds[f"{kind}{e}"] = ADV / src / f"eps{e}" / kind / name
        if not all(p.exists() for p in conds.values()):
            print(f"skip {name}: missing perturbed images for source {src}", flush=True)
            continue
        yn = [q for q in qa[name] if q["Answer"] in ("Yes", "No")]
        t0 = time.time()
        for c, path in conds.items():
            if (tgt, src, name, c) in done:
                continue
            with Image.open(path) as im:
                img = im.convert("RGB")
            raw = []
            for s in range(0, len(yn), BATCH):
                raw += model.ask(img, [q["Question"] for q in yn[s:s + BATCH]])
            row = {"target": tgt, "source": src, "image": name, "condition": c,
                   "model_config": model.config, "max_new_tokens": MAX_NEW,
                   "questions": [q["Question"] for q in yn],
                   "types": [q["Type"] for q in yn],
                   "gt": [q["Answer"] for q in yn],
                   "raw": raw, "pred": [parse_yn(r) for r in raw]}
            with OUT.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{n}] {tgt}<-{src} {name} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
