"""Convert VHM-7B (AAAI 2025; FitzPC/vhm_7B + FitzPC/vhm_7b_pretrain_vit, LLaVA-1.5-style layout) to the HF Llava layout
used by the other targets (R3, post hoc). Nothing is trained or changed in the weights.

What VHM runs at inference (official repo opendatalab/VHM, vhm/model/builder.py, vhm_arch.py, clip_encoder.py):
  * the vision tower is built with delay_load=True and then loaded from config.mm_vision_tower
    (FitzPC/vhm_7b_pretrain_vit, a CLIPVisionModel), so any vision weights inside the LLM checkpoint are not used;
  * patch features of the CLIP hidden states 8, 16 and 24 are concatenated (3 x 1024) and fed to an mlp2x_gelu
    projector; images are padded to a square with the mean colour (EarthVQA tiles are square already);
  * conversation template 'v1' (vicuna_v1).
HF LlavaForConditionalGeneration implements exactly this with vision_feature_layer = [8, 16, 24] and
vision_feature_select_strategy = 'default' (drop CLS). The vocabulary is padded from 32000 to 32064 rows as in
llava-1.5-7b-hf (row 32000 = <image>, 32001 = <pad>); padded rows are the mean row (deterministic).
  python convert_vhm.py
Output: /home/llm123/paper/LVLM/models/vhm-7b-hf/ (+ conversion_report.json, CONVERTED_OK)
"""
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

M = Path("/home/llm123/paper/LVLM/models")
SRC, VIT, LLAVA, DST = M / "vhm_7B", M / "vhm_7b_pretrain_vit", M / "llava-1.5-7b-hf", M / "vhm-7b-hf"
VOCAB = 32064


def main():
    DST.mkdir(parents=True, exist_ok=True)
    src_cfg = json.loads((SRC / "config.json").read_text())
    vit_cfg = json.loads((VIT / "config.json").read_text())
    rep = {"source": "FitzPC/vhm_7B + FitzPC/vhm_7b_pretrain_vit (hf-mirror, sha256 checked)",
           "mm_vision_select_layer": src_cfg["mm_vision_select_layer"], "vit_config": vit_cfg}
    # ---- vision tower (the one VHM loads at inference)
    sd = torch.load(VIT / "pytorch_model.bin", map_location="cpu", weights_only=True)
    vis = {}
    for k, v in sd.items():
        if k.endswith("position_ids"):
            continue
        if not k.startswith("vision_model."):
            raise KeyError(k)
        vis["vision_tower." + k] = v.to(torch.float16).contiguous()
    del sd
    # ---- LLM + projector
    gidx = json.loads((SRC / "pytorch_model.bin.index.json").read_text())["weight_map"]
    out_map, n_shard, skipped = {}, 0, []
    shards = sorted(set(gidx.values()))
    total = len(shards) + 1
    for shard in shards:
        sd = torch.load(SRC / shard, map_location="cpu", mmap=True, weights_only=True)
        part = {}
        for k, v in sd.items():
            if k.endswith("rotary_emb.inv_freq"):
                continue
            if k.startswith("model.vision_tower."):
                skipped.append(k)
                continue
            if k.startswith("model.mm_projector."):
                i = k.split(".")[2]
                nk = f"multi_modal_projector.linear_{1 if i == '0' else 2}.{k.split('.')[-1]}"
            elif k == "lm_head.weight":
                nk = "language_model.lm_head.weight"
            elif k.startswith("model."):
                nk = "language_model." + k
            else:
                raise KeyError(k)
            v = v.to(torch.float16)
            if nk in ("language_model.model.embed_tokens.weight", "language_model.lm_head.weight"):
                pad = v.float().mean(0, keepdim=True).to(torch.float16).expand(VOCAB - v.shape[0], -1)
                v = torch.cat([v, pad], 0)
            part[nk] = v.contiguous()
        n_shard += 1
        name = f"model-{n_shard:05d}-of-{total:05d}.safetensors"
        save_file(part, str(DST / name), metadata={"format": "pt"})
        out_map.update({k: name for k in part})
        del sd, part
    n_shard += 1
    name = f"model-{n_shard:05d}-of-{total:05d}.safetensors"
    save_file(vis, str(DST / name), metadata={"format": "pt"})
    out_map.update({k: name for k in vis})
    (DST / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": out_map}, indent=1))
    # ---- config / processor: llava-1.5-7b-hf with VHM's vision tower and feature layers
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
              "added_tokens.json", "generation_config.json", "processor_config.json", "chat_template.json"):
        if (LLAVA / f).exists():
            shutil.copy(LLAVA / f, DST / f)
    cfg = json.loads((LLAVA / "config.json").read_text())
    for k in ("image_size", "patch_size", "hidden_size", "intermediate_size", "num_attention_heads",
              "num_hidden_layers", "projection_dim", "layer_norm_eps", "hidden_act"):
        if k in vit_cfg:
            cfg["vision_config"][k] = vit_cfg[k]
    cfg["vision_feature_layer"] = list(src_cfg["mm_vision_select_layer"])
    cfg["vision_feature_select_strategy"] = "default"
    cfg["_name_or_path"] = "vhm-7b-hf (converted from FitzPC/vhm_7B)"
    (DST / "config.json").write_text(json.dumps(cfg, indent=1))
    pp = json.loads((VIT / "preprocessor_config.json").read_text())
    (DST / "preprocessor_config.json").write_text(json.dumps(pp, indent=1))
    rep.update(n_tensors=len(out_map), n_vision=len(vis), skipped_vision_keys_in_llm_ckpt=len(skipped),
               preprocessor=pp)
    (DST / "conversion_report.json").write_text(json.dumps(rep, indent=1))
    (DST / "CONVERTED_OK").write_text("ok\n")
    print(json.dumps({k: rep[k] for k in ("n_tensors", "n_vision", "skipped_vision_keys_in_llm_ckpt")}))


if __name__ == "__main__":
    main()
