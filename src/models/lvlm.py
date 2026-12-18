"""Unified minimal interface for the six LVLMs (S7; configs/preregistration.yaml: models / prompts).

Every model exposes
  generate(img, questions, kind)      -> raw strings (greedy, max_new_tokens 4 for yes/no else 8)
  first_logits(img, questions)        -> (n, V) float32 logits at the first answer position (clean query)
  class_ids                           -> {'Yes': [...], 'No': [...]} first text-bearing token of each surface variant
A-e2e sources (llava, blip2opt, qwen2vl) additionally expose
  answer_logits(x01, questions)       -> (n, V) logits, differentiable w.r.t. x01 (1,3,H,W) in [0,1]
which rebuilds pixel_values from x01 with torch ops mirroring the HF processor
(fidelity measured in S7 smoke: results/S7_smoke/*.json).
`img` is a PIL RGB image read from the uint8 attack-space file.
Only one model is resident at a time (15 GB host RAM, 16 GB GPU).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

MODELS = Path("/home/llm123/paper/LVLM/models")
MINIGPT_REPO = Path("/home/llm123/paper/LVLM/MiniGPT-4")
DEV = "cuda:0"
YN_SUFFIX = " Answer with yes or no."
SECONDARY_SUFFIX = {"integer": " Answer with a single number.",
                    "area_interval": " Answer with one interval such as 10%-20%.",
                    "rural_urban": " Answer with rural or urban.",
                    "mcq": " Answer with the option letter.",      # S7 freeze (DECISIONS F5)
                    "caption": "", "grounding": ""}
# S7 freezes (DECISIONS F5), verified on DIOR-RSVG / RSICD train items only
GROUNDING_PROMPT = {"qwen2vl": "Detect <|object_ref_start|>{}<|object_ref_end|>",       # coords normalised [0,1000)
                    "minigptv2": "[refer] give me the location of {}"}                 # official eval_ref.py; [0,100]
CAPTION_PROMPT = "Describe this image in one sentence."
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def max_new(kind: str) -> int:
    return {"yesno": 4, "caption": 40, "grounding": 40}.get(kind, 8)


def class_ids(tok) -> dict[str, list[int]]:
    """Same rule as scripts/s3_margin.py (skip whitespace-only tokens such as Llama's bare '▁')."""
    ids = {}
    for cls in ("Yes", "No"):
        s = set()
        for v in (cls, cls.lower(), " " + cls, " " + cls.lower()):
            e = [t for t in tok.encode(v, add_special_tokens=False) if tok.decode([t]).strip()]
            if e:
                s.add(e[0])
        ids[cls] = sorted(s)
    if set(ids["Yes"]) & set(ids["No"]):
        raise ValueError(f"overlapping class ids {ids}")
    return ids


def nf4(compute, skip):
    """NF4 for the LLM only. skip keeps the vision tower / connector in full precision: by default
    bitsandbytes would also quantise every vision Linear (S7 finding: 144 Linear4bit in LLaVA's CLIP tower)."""
    from transformers import BitsAndBytesConfig
    # transformers matches skip patterns with re.match (prefix from the module-name root), and
    # LLaVA / Qwen2-VL nest their towers under 'model.' -> give both forms
    pats = [s for k in skip for s in (k, f"model.{k}")] + ["lm_head"]
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute, bnb_4bit_quant_type="nf4",
                              llm_int8_skip_modules=pats)


def quant_census(model) -> dict:
    """Count Linear4bit vs plain Linear per top-level component name."""
    out: dict = {}
    for n, mod in model.named_modules():
        t = type(mod).__name__
        if t in ("Linear4bit", "Linear8bitLt", "Linear"):
            key = f"{n.split('.')[1] if n.startswith('model.') and n.count('.') > 1 else n.split('.')[0]}:{t}"
            out[key] = out.get(key, 0) + 1
    return out


def resize_norm(x01, size, mean=CLIP_MEAN, std=CLIP_STD, crop=False):
    """Bicubic (antialias) resize [+ shortest-edge resize & centre crop] + normalise, differentiable."""
    _, _, h, w = x01.shape
    if crop:
        nh, nw = (size, int(size * w / h)) if h <= w else (int(size * h / w), size)   # HF shortest-edge semantics
        y = F.interpolate(x01, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False)
        t, l = (nh - size) // 2, (nw - size) // 2
        y = y[..., t:t + size, l:l + size]
    else:
        y = F.interpolate(x01, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
    m = torch.tensor(mean, device=y.device, dtype=y.dtype).view(1, 3, 1, 1)
    sd = torch.tensor(std, device=y.device, dtype=y.dtype).view(1, 3, 1, 1)
    return (y - m) / sd


class Base:
    name = family = ""
    precision = {}

    def wrap(self, q: str, kind: str) -> str:
        return q + (YN_SUFFIX if kind == "yesno" else SECONDARY_SUFFIX[kind])

    def answer_logits(self, x01, questions):
        raise NotImplementedError(f"{self.name} is not an A-e2e source")


# ---------------------------------------------------------------- LLaVA-1.5-7B
class Llava(Base):
    name, family = "llava", "CLIP-L/14-336"

    def __init__(self, quant="nf4"):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        path = MODELS / "llava-1.5-7b-hf"
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        kw = {"quantization_config": nf4(torch.float16, ("vision_tower", "multi_modal_projector")),
              "dtype": torch.float16} if quant == "nf4" else {"dtype": torch.float16}
        self.model = LlavaForConditionalGeneration.from_pretrained(path, device_map=DEV, **kw).eval()
        self.precision = {"llm": quant, "compute": "fp16"}
        self.class_ids = class_ids(self.proc.tokenizer)
        ip = self.proc.image_processor
        self._size = ip.crop_size["height"]

    def _texts(self, questions, kind):
        return [self.proc.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": self.wrap(q, kind)}]}], add_generation_prompt=True)
            for q in questions]

    def _inputs(self, img, questions, kind="yesno"):
        return self.proc(images=[img] * len(questions), text=self._texts(questions, kind),
                         return_tensors="pt", padding=True).to(DEV, torch.float16)

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno"):
        inp = self._inputs(img, questions, kind)
        out = self.model.generate(**inp, max_new_tokens=max_new(kind), do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def first_logits(self, img, questions):
        return self.model(**self._inputs(img, questions)).logits[:, -1, :].float()

    def pixel_values(self, x01):
        return resize_norm(x01, self._size, crop=True)

    def answer_logits(self, x01, questions):
        dummy = Image.new("RGB", (x01.shape[-1], x01.shape[-2]))
        inp = self._inputs(dummy, questions)
        inp["pixel_values"] = self.pixel_values(x01).to(torch.float16).expand(len(questions), -1, -1, -1)
        return self.model(**inp).logits[:, -1, :].float()


# ---------------------------------------------------------------- BLIP-2 (OPT-2.7B / FlanT5-XL)
class Blip2(Base):
    family = "EVA-ViT-g"

    def __init__(self, which="opt", quant=None):
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        self.name = "blip2opt" if which == "opt" else "blip2t5"
        path = MODELS / ("blip2-opt-2.7b" if which == "opt" else "blip2-flan-t5-xl")
        self.dtype = torch.float16 if which == "opt" else torch.bfloat16
        self.is_t5 = which != "opt"
        self.proc = Blip2Processor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        kw = {"quantization_config": nf4(self.dtype, ("vision_model", "qformer", "language_projection")),
              "dtype": self.dtype} if quant == "nf4" else {"dtype": self.dtype}
        self.model = Blip2ForConditionalGeneration.from_pretrained(path, device_map=DEV, **kw).eval()
        self.precision = {"weights": quant or str(self.dtype).split(".")[-1]}
        self.class_ids = class_ids(self.proc.tokenizer)
        self._size = self.proc.image_processor.size["height"]

    def wrap(self, q, kind):
        # yes/no: 'Question: {q} Answer:' (yaml); other kinds keep the yaml secondary suffix inside the question
        return f"Question: {q}{'' if kind == 'yesno' else SECONDARY_SUFFIX[kind]} Answer:"

    def _inputs(self, img, questions, kind="yesno"):
        return self.proc(images=[img] * len(questions), text=[self.wrap(q, kind) for q in questions],
                         return_tensors="pt", padding=True).to(DEV, self.dtype)

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno"):
        out = self.model.generate(**self._inputs(img, questions, kind), max_new_tokens=max_new(kind), do_sample=False)
        dec = self.proc.batch_decode(out, skip_special_tokens=True)
        return [d.split("Answer:", 1)[1] if "Answer:" in d else d for d in dec]

    def _logits(self, inp):
        if self.is_t5:
            start = torch.full((inp["input_ids"].shape[0], 1), self.model.config.text_config.decoder_start_token_id,
                               device=DEV, dtype=torch.long)
            return self.model(**inp, decoder_input_ids=start).logits[:, 0, :].float()
        return self.model(**inp).logits[:, -1, :].float()

    @torch.no_grad()
    def first_logits(self, img, questions):
        return self._logits(self._inputs(img, questions))

    def pixel_values(self, x01):
        ip = self.proc.image_processor
        return resize_norm(x01, self._size, mean=tuple(ip.image_mean), std=tuple(ip.image_std))

    def answer_logits(self, x01, questions):
        dummy = Image.new("RGB", (x01.shape[-1], x01.shape[-2]))
        inp = self._inputs(dummy, questions)
        inp["pixel_values"] = self.pixel_values(x01).to(self.dtype).expand(len(questions), -1, -1, -1)
        return self._logits(inp)


# ---------------------------------------------------------------- InstructBLIP-Vicuna-7B
class InstructBlip(Base):
    name, family = "instructblip", "EVA-ViT-g"

    def __init__(self, quant="nf4"):
        from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
        path = MODELS / "instructblip-vicuna-7b"
        self.proc = InstructBlipProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        self.model = InstructBlipForConditionalGeneration.from_pretrained(
            path, quantization_config=nf4(torch.float16, ("vision_model", "qformer", "language_projection")),
            dtype=torch.float16, device_map=DEV).eval()
        self.precision = {"llm": "nf4", "compute": "fp16"}
        self.class_ids = class_ids(self.proc.tokenizer)

    def _inputs(self, img, questions, kind="yesno"):
        return self.proc(images=[img] * len(questions), text=[self.wrap(q, kind) for q in questions],
                         return_tensors="pt", padding=True).to(DEV, torch.float16)

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno"):
        inp = self._inputs(img, questions, kind)
        out = self.model.generate(**inp, max_new_tokens=max_new(kind), do_sample=False)
        L = inp["input_ids"].shape[1]
        if out.shape[1] > L and torch.equal(out[:, :L], inp["input_ids"]):
            out = out[:, L:]
        return self.proc.batch_decode(out, skip_special_tokens=True)

    @torch.no_grad()
    def first_logits(self, img, questions):
        return self.model(**self._inputs(img, questions)).logits[:, -1, :].float()


# ---------------------------------------------------------------- Qwen2-VL-7B-Instruct
class Qwen2VL(Base):
    name, family = "qwen2vl", "Qwen2-VL-ViT"
    PIXELS = 448 * 448     # min_pixels = max_pixels (preregistration.yaml)

    def __init__(self, quant="nf4"):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        path = MODELS / "Qwen2-VL-7B-Instruct"
        self.proc = AutoProcessor.from_pretrained(path, min_pixels=self.PIXELS, max_pixels=self.PIXELS)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            path, quantization_config=nf4(torch.bfloat16, ("visual",)), dtype=torch.bfloat16, device_map=DEV).eval()
        self.precision = {"llm": "nf4", "compute": "bf16", "pixels": self.PIXELS}
        self.class_ids = class_ids(self.proc.tokenizer)
        ip = self.proc.image_processor
        self.patch, self.merge, self.tp = ip.patch_size, ip.merge_size, ip.temporal_patch_size
        self.mean, self.std = tuple(ip.image_mean), tuple(ip.image_std)

    def _inputs(self, img, questions, kind="yesno"):
        texts = [self.proc.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": self.wrap(q, kind)}]}],
            tokenize=False, add_generation_prompt=True) for q in questions]
        return self.proc(text=texts, images=[img] * len(questions), return_tensors="pt", padding=True).to(DEV)

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno"):
        inp = self._inputs(img, questions, kind)
        out = self.model.generate(**inp, max_new_tokens=max_new(kind), do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def first_logits(self, img, questions):
        return self.model(**self._inputs(img, questions)).logits[:, -1, :].float()

    def pixel_values(self, x01):
        """x01 -> flattened patches exactly as Qwen2VLImageProcessor (resize to 448x448, normalise, patchify)."""
        side = int(round(self.PIXELS ** 0.5))
        y = resize_norm(x01, side, mean=self.mean, std=self.std)[0]           # (3, H, W)
        y = y.unsqueeze(0).repeat(self.tp, 1, 1, 1)                           # (tp, 3, H, W)
        gh = gw = side // self.patch
        m, p = self.merge, self.patch
        y = y.reshape(1, self.tp, 3, gh // m, m, p, gw // m, m, p)
        y = y.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return y.reshape(gh * gw, 3 * self.tp * p * p), torch.tensor([[1, gh, gw]], device=x01.device)

    def answer_logits(self, x01, questions):
        dummy = Image.new("RGB", (x01.shape[-1], x01.shape[-2]))
        inp = self._inputs(dummy, questions)
        pv, thw = self.pixel_values(x01)
        inp["pixel_values"] = pv.to(torch.bfloat16).repeat(len(questions), 1)
        inp["image_grid_thw"] = thw.repeat(len(questions), 1)
        return self.model(**inp).logits[:, -1, :].float()


# ---------------------------------------------------------------- MiniGPT-v2 (official repo)
class MiniGPTv2(Base):
    name, family = "minigptv2", "EVA-ViT-g"

    def __init__(self, quant=None):
        cwd = os.getcwd()
        sys.path.insert(0, str(MINIGPT_REPO))
        os.chdir(MINIGPT_REPO)
        try:
            from minigpt4.common.config import Config
            from minigpt4.common.registry import registry
            from minigpt4.conversation.conversation import CONV_VISION_minigptv2
            import minigpt4.models  # noqa: F401  (registration)
            import minigpt4.processors  # noqa: F401

            class Args:
                cfg_path = "eval_configs/minigptv2_eval.yaml"
                options = None
            cfg = Config(Args())
            mc = cfg.model_cfg
            mc.device_8bit = 0
            self.model = registry.get_model_class(mc.arch).from_config(mc).to(DEV).eval()
            self.lora_report = self._reload_lora(mc.ckpt)
            vp = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
            self.vis = registry.get_processor_class(vp.name).from_config(vp)
            self.conv = CONV_VISION_minigptv2.copy()
            self.conv.system = ""
            # official low_resource path (base_model.init_llm) = bitsandbytes NF4 4-bit, fp16 compute
            self.precision = {"llm": "nf4 (official low_resource)" if mc.low_resource else "fp16", "vit": "fp16"}
        finally:
            os.chdir(cwd)
        self.tok = self.model.llama_tokenizer
        self.class_ids = class_ids(self.tok)
        # Llama-2-7b-chat-hf generation_config.json ships pad_token_id=32000 (= vocab_size, out of range). HF writes it
        # into rows of a batch that hit </s> early and then embeds it -> CUDA index assert (DECISIONS F13). Use </s>:
        # the official decode drops everything after </s>, so no output that did not crash before can change.
        lm = self.model.llama_model
        inner = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        gc = inner.generation_config
        if gc.pad_token_id is None or gc.pad_token_id >= inner.config.vocab_size:
            gc.pad_token_id = gc.eos_token_id

    def _reload_lora(self, ckpt_path):
        """The official loader uses load_state_dict(strict=False); with peft >= 0.x the LoRA keys are
        'lora_A.default.weight' while the checkpoint stores 'lora_A.weight', so LoRA would be silently
        dropped. Remap, reload, and assert every checkpoint tensor lands in the model (S7 finding)."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        own = self.model.state_dict()
        remap = {}
        # rotary inv_freq buffers are recomputed (not stored) by current transformers: deterministic, skipped
        skipped = [k for k in sd if k.endswith("rotary_emb.inv_freq")]
        sd = {k: v for k, v in sd.items() if k not in set(skipped)}
        for k, v in sd.items():
            k2 = k if k in own else k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                ".lora_B.weight", ".lora_B.default.weight")
            remap[k2] = v
        missing_before = sum(k not in own for k in sd)
        res = self.model.load_state_dict(remap, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"MiniGPT-v2 checkpoint keys not in model: {res.unexpected_keys[:5]}")
        now = self.model.state_dict()
        bad = [k for k, v in remap.items() if not torch.allclose(now[k].detach().cpu().float(), v.float(), atol=1e-3)]
        if bad:
            raise RuntimeError(f"{len(bad)} checkpoint tensors not loaded, e.g. {bad[:3]}")
        return {"checkpoint_tensors": len(sd), "skipped_rotary_inv_freq": len(skipped),
                "unmatched_before_remap": missing_before, "unexpected_after": 0}

    def wrap(self, q, kind):
        return "[vqa] " + super().wrap(q, kind)

    def _texts(self, questions, kind, raw=False):
        out = []
        for q in questions:
            c = self.conv.copy()
            c.append_message(c.roles[0], "<Img><ImageHere></Img> " + (q if raw else self.wrap(q, kind)))
            c.append_message(c.roles[1], None)
            out.append(c.get_prompt())
        return out

    def _image(self, img, n):
        return self.vis(img).unsqueeze(0).repeat(n, 1, 1, 1).to(DEV)

    @torch.no_grad()
    def generate(self, img, questions, kind="yesno", raw=False):
        return self.model.generate(self._image(img, len(questions)), self._texts(questions, kind, raw),
                                   max_new_tokens=max_new(kind), do_sample=False)

    @torch.no_grad()
    def first_logits(self, img, questions):
        m = self.model
        emb, _ = m.encode_img(self._image(img, len(questions)))
        batch = [m.get_context_emb(t, [e[None]]) for t, e in zip(self._texts(questions, "yesno"), emb)]
        L = max(b.shape[1] for b in batch)
        embs = torch.zeros(len(batch), L, batch[0].shape[2], dtype=batch[0].dtype, device=DEV)
        att = torch.zeros(len(batch), L, dtype=torch.int, device=DEV)
        for i, b in enumerate(batch):
            embs[i, -b.shape[1]:] = b[0]
            att[i, -b.shape[1]:] = 1
        with m.maybe_autocast():
            return m.llama_model(inputs_embeds=embs, attention_mask=att).logits[:, -1, :].float()


# ---------------------------------------------------------------- GeoChat-7B (exploratory target, DECISIONS F20)
class GeoChat(Llava):
    """GeoChat (CVPR 2024): LLaVA-1.5 fine-tuned on remote sensing data, CLIP-L/14 at 504 px. Converted to the HF Llava
    layout by scripts/convert_geochat.py. Same NF4 deployment, yes/no suffix, batching and greedy decoding as LLaVA; the
    prompt follows GeoChat's official conversation template (conv_mode llava_v1, geochat/conversation.py)."""
    name, family = "geochat", "CLIP-L/14-336"
    SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the human's questions.")

    def __init__(self, quant="nf4"):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        path = MODELS / "geochat-7b-hf"
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        kw = {"quantization_config": nf4(torch.float16, ("vision_tower", "multi_modal_projector")),
              "dtype": torch.float16} if quant == "nf4" else {"dtype": torch.float16}
        self.model = LlavaForConditionalGeneration.from_pretrained(path, device_map=DEV, **kw).eval()
        self.precision = {"llm": quant, "compute": "fp16"}
        self.class_ids = class_ids(self.proc.tokenizer)
        self._size = self.proc.image_processor.crop_size["height"]

    def _texts(self, questions, kind):
        return [f"{self.SYSTEM} USER: <image>\n{self.wrap(q, kind)} ASSISTANT:" for q in questions]


REGISTRY = {"llava": Llava, "blip2opt": lambda **k: Blip2("opt", **k), "blip2t5": lambda **k: Blip2("t5", **k),
            "instructblip": InstructBlip, "qwen2vl": Qwen2VL, "minigptv2": MiniGPTv2,
            # precision-control variants (preregistration secondary: E_sub200, A-enc eps*)
            "llava_fp16": lambda **k: _renamed(Llava(quant="fp16"), "llava_fp16"),
            "blip2opt_nf4": lambda **k: _renamed(Blip2("opt", quant="nf4"), "blip2opt_nf4"),
            # exploratory remote-sensing target added after the evaluation (not pre-registered; DECISIONS F20)
            "geochat": GeoChat}


def _renamed(m, name):
    m.name = name
    return m
E2E_SOURCES = ("blip2opt", "llava", "qwen2vl")


def load(name: str, **kw):
    """Load a model with every parameter frozen: attacks need d loss / d x only, and .backward() would otherwise
    also accumulate a .grad buffer per parameter (S12: +7 GiB for blip2opt fp16 -> OOM). Input gradients are
    unchanged (parameter gradients never enter them)."""
    m = REGISTRY[name](**kw)
    for prm in m.model.parameters():
        prm.requires_grad_(False)
    return m
