"""Additional held-out targets of the second revision (R2, post hoc; never part of the frozen protocol).

qwen25vl   Qwen2.5-VL-7B-Instruct, a newer general-purpose LVLM whose ViT (window attention, SwiGLU, RMSNorm) was
           re-trained from scratch and differs from the Qwen2-VL source tower. Deployment identical to the frozen
           Qwen2-VL target: LLM in 4-bit NF4 with bf16 compute, vision tower in full precision, fixed 448 x 448 input
           (min_pixels = max_pixels), official chat template, question + " Answer with yes or no.", greedy decoding.
earthdial  EarthDial-4B-RGB (remote-sensing-specific instruction-tuned LVLM; InternViT-300M + Phi-3-mini). Deployed
           without quantisation (bf16, the released precision), one 448 x 448 tile, ImageNet normalisation and the
           phi3-chat template, as in the authors' single-image inference script; greedy decoding, at most 4 tokens.
Both use the frozen parser and the frozen class-token rule for the margins.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import lvlm  # noqa: E402
from models.lvlm import DEV, MODELS, class_ids, nf4  # noqa: E402


class Qwen25VL(lvlm.Qwen2VL):
    name, family = "qwen25vl", "Qwen2.5-VL-ViT"

    def __init__(self, quant="nf4"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        path = MODELS / "Qwen2.5-VL-7B-Instruct"
        self.proc = AutoProcessor.from_pretrained(path, min_pixels=self.PIXELS, max_pixels=self.PIXELS)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, quantization_config=nf4(torch.bfloat16, ("visual",)), dtype=torch.bfloat16, device_map=DEV).eval()
        self.precision = {"llm": "nf4", "compute": "bf16", "pixels": self.PIXELS}
        self.class_ids = class_ids(self.proc.tokenizer)


class VHM(lvlm.Llava):
    """VHM-7B (AAAI 2025): LLaVA-1.5-style remote sensing VLM trained with honesty data (deceptive questions about
    absent objects); vision tower CLIP-L/14-336 continued-pretrained on remote sensing data, features of layers
    8/16/24 concatenated. Converted to the HF Llava layout by scripts/rev/convert_vhm.py. Same NF4 deployment,
    yes/no suffix, batching and greedy decoding as LLaVA; prompt = VHM's training template 'v1' (vicuna_v1)."""
    name, family = "vhm", "CLIP-L/14-336 (VHM)"
    SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the user's questions.")

    def __init__(self, quant="nf4"):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        path = MODELS / "vhm-7b-hf"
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


def _internvl_like(name, family, path, quant):
    import internvl_target as IT

    class M(IT.InternVL25):
        def __init__(self, quant=quant):
            from transformers import AutoModel, AutoTokenizer
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode
            kw = {}
            if quant == "nf4":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["vision_model", "mlp1", "language_model.lm_head", "lm_head"])
            self.model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                   use_flash_attn=False, trust_remote_code=True,
                                                   device_map={"": 0}, **kw).eval()
            self.n_rope_fixed = IT.fix_rotary_buffers(self.model)
            self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
            self.tok.padding_side = "left"
            self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
            self.class_ids = class_ids(self.tok)
            self.tf = T.Compose([T.Resize((IT.SIDE, IT.SIDE), interpolation=InterpolationMode.BICUBIC),
                                 T.ToTensor(), T.Normalize(IT.MEAN, IT.STD)])
            self.precision = {"llm": quant or "bf16", "compute": "bf16", "pixels": IT.SIDE ** 2, "tiles": 1}
            from importlib import import_module
            conv = import_module(type(self.model).__module__.rsplit(".", 1)[0] + ".conversation")
            self._conv = conv.get_conv_template
            self.sep = self._conv(self.model.template).sep.strip()
            self.eos = self.tok.convert_tokens_to_ids(self.sep)

    M.name, M.family = name, family
    return M


# R3 (third revision, post hoc): the two remote sensing VLMs with the yes/no suffix of the authors' own VQA
# evaluation code instead of the shared " Answer with yes or no." (EarthDial: src/earthdial/eval/rs_vqa/vqa_test.py;
# GeoChat: docs/Evaluation.md, LRBEN/HRBEN). Everything else (template, precision, decoding, parser) is unchanged.
AUTHOR_SUFFIX = {"earthdial_sw": " Answer the question using a single word.",
                 "geochat_sw": " Answer the question using a single word or phrase."}


def _author_prompt(base_factory, name):
    def make(**k):
        m = base_factory(**k)
        suffix = AUTHOR_SUFFIX[name]
        base_wrap = m.wrap
        m.wrap = lambda q, kind, _b=base_wrap: (q + suffix) if kind == "yesno" else _b(q, kind)
        m.name = name
        return m
    return make


def register():
    lvlm.REGISTRY["qwen25vl"] = Qwen25VL
    lvlm.REGISTRY["earthdial"] = lambda **k: _internvl_like("earthdial", "InternViT-300M (EarthDial)",
                                                            MODELS / "EarthDial_4B_RGB", None)(**k)
    lvlm.REGISTRY["earthdial_sw"] = _author_prompt(lvlm.REGISTRY["earthdial"], "earthdial_sw")
    lvlm.REGISTRY["geochat_sw"] = _author_prompt(lvlm.GeoChat, "geochat_sw")
    lvlm.REGISTRY["vhm"] = VHM


FAMILY = {"qwen25vl": "Qwen2.5-VL-ViT", "earthdial": "InternViT-300M (EarthDial)",
          "earthdial_sw": "InternViT-300M (EarthDial)", "geochat_sw": "CLIP-L/14-336",
          "vhm": "CLIP-L/14-336 (VHM)"}
INPUT_SIDE = {"qwen25vl": 448, "earthdial": 448, "earthdial_sw": 448, "geochat_sw": 504, "vhm": 336}
NAMES = tuple(FAMILY)
