"""Build EarthDial-4B-RGB on the meta device (no weights, no GPU) to check that its remote code, the local patches and
the config load, and that every parameter name matches the checkpoint index. Prints the tokenizer ids the runner uses.
    python scripts/rev/check_earthdial_meta.py
"""
import json
from importlib import import_module

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModel, AutoTokenizer

P = "/home/llm123/paper/LVLM/models/EarthDial_4B_RGB"
cfg = AutoConfig.from_pretrained(P, trust_remote_code=True)
cfg.llm_config.attn_implementation = "eager"
with init_empty_weights():
    m = AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.bfloat16)
print("model:", type(m).__name__, "| llm:", type(m.language_model).__name__, "| template:", m.template,
      "| params (B):", round(sum(x.numel() for x in m.parameters()) / 1e9, 3))
idx = json.load(open(P + "/model.safetensors.index.json"))["weight_map"]
names = {n for n, _ in m.named_parameters()}
print("params missing in checkpoint:", [n for n in names if n not in idx][:8])
print("checkpoint keys not in model:", [n for n in idx if n not in names][:8])
tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True, use_fast=False)
conv = import_module(type(m).__module__.rsplit(".", 1)[0] + ".conversation")
c = conv.get_conv_template(m.template)
print("sep:", repr(c.sep), "| IMG_CONTEXT id:", tok.convert_tokens_to_ids("<IMG_CONTEXT>"),
      "| sep id:", tok.convert_tokens_to_ids(c.sep.strip()))
print("CHECK DONE")
