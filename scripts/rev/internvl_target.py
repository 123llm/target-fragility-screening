"""InternVL2.5-8B as an additional, held-out target (R1, post hoc; never part of the frozen protocol).

It is the only target with an InternViT encoder (InternViT-300M-448px), i.e. a fourth encoder family that no
source uses, and a newer LLM (InternLM2.5-7B-Chat). Deployment follows the frozen rules of the other targets:
  * LLM in 4-bit NF4 with bf16 compute; vision encoder, connector (mlp1) and output head in full precision;
  * one fixed 448x448 tile (max_num = 1, so no thumbnail), PIL bicubic resize + ImageNet normalisation, as the
    official preprocessing does for a single tile -- fixed input size, like Qwen2-VL at 448^2;
  * the official chat template; question + " Answer with yes or no."; greedy decoding, at most 4 new tokens;
  * replies parsed by the frozen parser (first alphabetic word yes/no, else INVALID).
The vendored modeling code is the locally patched copy for transformers 5.x (readme/InternVL2_5-8B.md); the
non-persistent RoPE buffers are rebuilt after loading (they are garbage after meta-device materialisation).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from models.lvlm import DEV, MODELS, Base, class_ids  # noqa: E402

PATH = MODELS / "InternVL2_5-8B"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIDE = 448


def fix_rotary_buffers(model):
    n = 0
    for mod in model.modules():
        if all(hasattr(mod, k) for k in ("_set_cos_sin_cache", "inv_freq", "dim", "base")):
            dev = mod.inv_freq.device
            mod.inv_freq = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.float32, device=dev) / mod.dim))
            mod._set_cos_sin_cache(mod.max_seq_len_cached, dev, torch.float32)
            n += 1
    return n


class InternVL25(Base):
    name, family = "internvl25", "InternViT-300M"

    def __init__(self, quant="nf4"):
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                               llm_int8_skip_modules=["vision_model", "mlp1", "language_model.output", "output"])
        self.model = AutoModel.from_pretrained(PATH, dtype=torch.bfloat16, quantization_config=q,
                                               low_cpu_mem_usage=True, use_flash_attn=False, trust_remote_code=True,
                                               device_map={"": 0}).eval()
        self.n_rope_fixed = fix_rotary_buffers(self.model)
        self.tok = AutoTokenizer.from_pretrained(PATH, trust_remote_code=True, use_fast=False)
        self.tok.padding_side = "left"
        self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.class_ids = class_ids(self.tok)
        self.tf = T.Compose([T.Resize((SIDE, SIDE), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                             T.Normalize(MEAN, STD)])
        self.precision = {"llm": quant, "compute": "bf16", "pixels": SIDE * SIDE, "tiles": 1}
        from importlib import import_module
        conv = import_module(type(self.model).__module__.rsplit(".", 1)[0] + ".conversation")
        self._conv = conv.get_conv_template
        self.sep = self._conv(self.model.template).sep.strip()
        self.eos = self.tok.convert_tokens_to_ids(self.sep)

    def _queries(self, questions, kind):
        out = []
        for q in questions:
            t = self._conv(self.model.template)
            t.system_message = self.model.system_message
            t.append_message(t.roles[0], "<image>\n" + self.wrap(q, kind))
            t.append_message(t.roles[1], None)
            img = "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>"
            out.append(t.get_prompt().replace("<image>", img, 1))
        return out

    def _inputs(self, img, questions, kind):
        enc = self.tok(self._queries(questions, kind), return_tensors="pt", padding=True).to(DEV)
        pv = self.tf(img.convert("RGB"))[None].to(DEV, torch.bfloat16).repeat(len(questions), 1, 1, 1)
        return pv, enc["input_ids"], enc["attention_mask"]

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno"):
        pv, ids, am = self._inputs(img, questions, kind)
        out = self.model.generate(pixel_values=pv, input_ids=ids, attention_mask=am, max_new_tokens=4,
                                  do_sample=False, eos_token_id=self.eos)
        return [r.split(self.sep)[0].strip() for r in self.tok.batch_decode(out, skip_special_tokens=True)]

    @torch.no_grad()
    def first_logits(self, img, questions):
        pv, ids, am = self._inputs(img, questions, "yesno")
        pos = (am.long().cumsum(-1) - 1).clamp_min(0)
        out = self.model(pixel_values=pv, input_ids=ids, attention_mask=am, position_ids=pos,
                         image_flags=torch.ones(len(questions), 1, dtype=torch.long, device=DEV))
        return out.logits[:, -1, :].float()


def register():
    from models import lvlm
    lvlm.REGISTRY["internvl25"] = InternVL25
