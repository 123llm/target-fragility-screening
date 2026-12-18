"""Convert GeoChat-7B (original LLaVA-1.5 layout, MBZUAI/geochat-7B @ cca91eb4) to the HF Llava layout used by the other
targets, for the exploratory remote-sensing target (DECISIONS F20). Nothing is trained or changed in the weights.

What GeoChat actually runs at inference (official repo, geochat/model/builder.py + multimodal_encoder/clip_encoder.py):
  * the vision tower is re-loaded from openai/clip-vit-large-patch14-336 by vision_tower.load_model() and its position
    embedding is interpolated 24x24 -> 36x36 (bicubic, align_corners=True) for 504x504 inputs;
  * the LLM and the mlp2x_gelu projector come from the GeoChat checkpoint.
Here the vision tower is therefore taken from llava-1.5-7b-hf (the same openai CLIP-L/14-336 weights) and the position
embedding is interpolated with GeoChat's procedure; both are CHECKED against the vision weights stored in the GeoChat
checkpoint (max |diff| reported). The LLM vocabulary is padded from 32000 to 32064 rows as in llava-1.5-7b-hf (row
32000 = <image>, replaced by image features; 32001 = <pad>); padded rows are the mean row (deterministic).
Shards are read with mmap and written one at a time (host RAM 15 GB).
  python scripts/convert_geochat.py
Output: /home/llm123/paper/LVLM/models/geochat-7b-hf/  (+ conversion_report.json)
"""
import json
import math
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

SRC = Path("/home/llm123/paper/LVLM/models/geochat-7B")
LLAVA = Path("/home/llm123/paper/LVLM/models/llava-1.5-7b-hf")
DST = Path("/home/llm123/paper/LVLM/models/geochat-7b-hf")
IMG, PATCH, VOCAB = 504, 14, 32064


def geochat_interpolate(pos):
    """Exact copy of GeoChat CLIPVisionTower.clip_interpolate_embeddings (weights (577, 1024) -> (1297, 1024))."""
    pos = pos.unsqueeze(0)
    _, seq, dim = pos.shape
    tok, img = pos[:, :1, :], pos[:, 1:, :].permute(0, 2, 1)
    s1 = int(math.sqrt(seq - 1))
    img = img.reshape(1, dim, s1, s1)
    new = nn.functional.interpolate(img, size=IMG // PATCH, mode="bicubic", align_corners=True)
    new = new.reshape(1, dim, (IMG // PATCH) ** 2).permute(0, 2, 1)
    return torch.cat([tok, new], dim=1)[0]


def main():
    DST.mkdir(parents=True, exist_ok=True)
    rep = {"source": str(SRC), "revision": "cca91eb4c40d833c60579a5af95a7514181fe291"}
    # ---- vision tower from llava-1.5-7b-hf (openai CLIP-L/14-336) + GeoChat interpolation
    idx = json.loads((LLAVA / "model.safetensors.index.json").read_text())["weight_map"]
    vis = {}
    for shard in sorted({f for k, f in idx.items() if k.startswith("vision_tower.")}):
        t = load_file(str(LLAVA / shard))
        vis.update({k: v for k, v in t.items() if k.startswith("vision_tower.")})
        del t
    pe = "vision_tower.vision_model.embeddings.position_embedding.weight"
    vis[pe] = geochat_interpolate(vis[pe].float()).to(torch.float16)
    vis = {k: v.to(torch.float16).contiguous() for k, v in vis.items()}
    # ---- GeoChat LLM + projector
    gidx = json.loads((SRC / "pytorch_model.bin.index.json").read_text())["weight_map"]
    out_map, n_shard, diffs = {}, 0, {}
    for shard in sorted(set(gidx.values())):
        sd = torch.load(SRC / shard, map_location="cpu", mmap=True, weights_only=True)
        part = {}
        for k, v in sd.items():
            if k.endswith("rotary_emb.inv_freq"):
                continue
            if k.startswith("model.vision_tower.vision_tower."):          # check only: GeoChat reloads CLIP at inference
                hk = "vision_tower." + k[len("model.vision_tower.vision_tower."):]
                if hk in vis and vis[hk].shape == v.shape:
                    diffs[hk] = float((vis[hk].float() - v.float()).abs().max())
                else:
                    diffs[hk] = f"shape {tuple(v.shape)} vs {tuple(vis[hk].shape) if hk in vis else None}"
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
        name = f"model-{n_shard:05d}-of-00003.safetensors"
        save_file(part, str(DST / name), metadata={"format": "pt"})
        out_map.update({k: name for k in part})
        del sd, part
    n_shard += 1
    name = f"model-{n_shard:05d}-of-00003.safetensors"
    save_file(vis, str(DST / name), metadata={"format": "pt"})
    out_map.update({k: name for k in vis})
    (DST / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": out_map}, indent=1))
    # ---- config / processor: llava-1.5-7b-hf with a 504-px vision tower
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
              "added_tokens.json", "generation_config.json", "processor_config.json"):
        if (LLAVA / f).exists():
            shutil.copy(LLAVA / f, DST / f)
    cfg = json.loads((LLAVA / "config.json").read_text())
    cfg["vision_config"]["image_size"] = IMG
    cfg["_name_or_path"] = "geochat-7b-hf (converted from MBZUAI/geochat-7B)"
    (DST / "config.json").write_text(json.dumps(cfg, indent=1))
    pp = json.loads((LLAVA / "preprocessor_config.json").read_text())
    pp["size"] = {"shortest_edge": IMG}
    pp["crop_size"] = {"height": IMG, "width": IMG}
    (DST / "preprocessor_config.json").write_text(json.dumps(pp, indent=1))
    num = [v for v in diffs.values() if isinstance(v, float)]
    rep.update(n_tensors=len(out_map), vision_check_n=len(diffs), vision_check_max_abs_diff=max(num) if num else None,
               vision_check_shape_mismatch={k: v for k, v in diffs.items() if not isinstance(v, float)},
               position_embedding_diff=diffs.get(pe))
    (DST / "conversion_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_tensors", "vision_check_n", "vision_check_max_abs_diff",
                                          "position_embedding_diff")}))


if __name__ == "__main__":
    main()
