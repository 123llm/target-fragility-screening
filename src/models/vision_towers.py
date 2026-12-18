"""Extract and load ONLY the vision tower from local LVLM checkpoints.

Rationale (S1 audit): full checkpoints exceed the 15 GB host RAM
(instructblip fp32 = 31.7 GB, blip2 fp32 = 15.0/15.8 GB, Qwen2-VL bf16 = 16.6 GB).
We never load a full LVLM. We stream only the vision-tower tensors out of the
safetensors shards and build a standalone encoder module.

This module is read-only with respect to the original model directories.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from torch import nn

MODELS_ROOT = Path("/home/llm123/paper/LVLM/models")


def _read_safetensors_index(model_dir: Path) -> dict:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    # single-shard layout
    single = sorted(model_dir.glob("*.safetensors"))
    if len(single) == 1:
        return {k: single[0].name for k in _header_keys(single[0])}
    raise FileNotFoundError(f"no safetensors index or single shard in {model_dir}")


def _header_keys(path: Path) -> list[str]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return [k for k in header if k != "__metadata__"]


def _shard_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def load_tensors(model_dir: Path, prefix: str, strip_prefix: str | None = None) -> dict:
    """Stream only tensors whose name starts with `prefix` out of the shards.

    Returns a dict with `strip_prefix` removed from every key.
    """
    weight_map = _read_safetensors_index(model_dir)
    wanted = {k: v for k, v in weight_map.items() if k.startswith(prefix)}
    if not wanted:
        raise KeyError(f"no tensors with prefix {prefix!r} in {model_dir}")

    by_shard: dict[str, list[str]] = {}
    for k, shard in wanted.items():
        by_shard.setdefault(shard, []).append(k)

    out: dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        path = model_dir / shard
        header = _shard_header(path)
        with open(path, "rb") as fh:
            base = 8 + struct.unpack("<Q", fh.read(8))[0]
            for k in keys:
                meta = header[k]
                start, end = meta["data_offsets"]
                fh.seek(base + start)
                raw = fh.read(end - start)
                dtype = {
                    "F16": torch.float16, "F32": torch.float32,
                    "BF16": torch.bfloat16, "I64": torch.int64,
                    "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool,
                }[meta["dtype"]]
                t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(meta["shape"])
                key = k[len(strip_prefix):] if strip_prefix and k.startswith(strip_prefix) else k
                out[key] = t.clone()
    return out


# --------------------------------------------------------------------------
# Per-model vision tower specifications (verified in S1 audit)
# --------------------------------------------------------------------------

SPECS = {
    # EVA-CLIP ViT-g/14-224, used by blip2-opt-2.7b / blip2-flan-t5-xl / instructblip
    "eva_vit_g_blip2opt": {
        "dir": MODELS_ROOT / "blip2-opt-2.7b",
        "prefix": "vision_model.",
        "strip": "vision_model.",
        "arch": "eva_clip_vision",
        "cfg": dict(hidden_size=1408, num_hidden_layers=39, num_attention_heads=16,
                    intermediate_size=6144, image_size=224, patch_size=14),
        "preproc": dict(size=224, mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711], crop=False),
    },
    # CLIP ViT-L/14-336, used by llava-1.5-7b
    "clip_vit_l_llava": {
        "dir": MODELS_ROOT / "llava-1.5-7b-hf",
        "prefix": "vision_tower.vision_model.",
        "strip": "vision_tower.vision_model.",
        "arch": "clip_vision",
        "cfg": dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                    intermediate_size=4096, image_size=336, patch_size=14),
        "preproc": dict(size=336, mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711], crop=True),
    },
    # Qwen2-VL native ViT, dynamic resolution
    "qwen2vl_vit": {
        "dir": MODELS_ROOT / "Qwen2-VL-7B-Instruct",
        "prefix": "visual.",
        "strip": "visual.",
        "arch": "qwen2vl_vit",
        "cfg": dict(embed_dim=1280, depth=32, num_heads=16, patch_size=14,
                    spatial_merge_size=2, temporal_patch_size=2),
        # S4/S7: Qwen2-VL fixed at 448x448 (min_pixels = max_pixels = 200704), Qwen image_mean/std = OpenAI CLIP
        "preproc": dict(size=448, mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711], crop=False),
    },
}


class ClipVisionTower(nn.Module):
    """Standalone HF-style CLIPVisionModel built from raw state dict.

    ``feature="llava"`` returns exactly what LLaVA-1.5 feeds its projector:
    hidden_states[vision_feature_layer=-2] with the CLS token dropped
    (``vision_feature_select_strategy="default"``, S1 audit of config.json).
    ``feature="last"`` returns last_hidden_state (all tokens).
    """

    def __init__(self, cfg: dict, feature: str = "llava"):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel
        self.config = CLIPVisionConfig(**cfg)
        self.model = CLIPVisionModel(self.config)
        self.feature = feature

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.feature == "llava":
            out = self.model(pixel_values=pixel_values, output_hidden_states=True)
            return out.hidden_states[-2][:, 1:]
        return self.model(pixel_values=pixel_values).last_hidden_state


class EvaClipVisionTower(nn.Module):
    """EVA-CLIP ViT-g tower as shipped inside BLIP-2 / InstructBLIP.

    HF implements this architecture as ``Blip2VisionModel`` (fused qkv,
    ``class_embedding`` of shape (1, 1, H), ``position_embedding`` of shape
    (1, N+1, H)). Verified against local checkpoint tensor shapes in the S1 audit.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import Blip2VisionConfig, Blip2VisionModel
        self.config = Blip2VisionConfig(projection_dim=512, **cfg)
        self.model = Blip2VisionModel(self.config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).last_hidden_state


class Qwen2VisionTower(nn.Module):
    """Qwen2-VL ViT, tower only. Input: normalised (B, 3, 448, 448) images; output: the last ViT block
    output BEFORE PatchMerger (the connector input), shape (B, (448/14)^2, 1280).
    Patchify mirrors Qwen2VLImageProcessor (temporal duplication, merge-ordered patches); the
    PatchEmbed view order (C, tp, p, p) is matched by the permutation below."""

    def __init__(self, model_dir: Path):
        super().__init__()
        from transformers import AutoConfig
        from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VisionTransformerPretrainedModel
        vcfg = AutoConfig.from_pretrained(model_dir).vision_config
        vcfg._attn_implementation = "sdpa"
        self.model = Qwen2VisionTransformerPretrainedModel._from_config(vcfg)
        self.p, self.m, self.tp = vcfg.patch_size, vcfg.spatial_merge_size, vcfg.temporal_patch_size

    def patchify(self, y: torch.Tensor):
        _, h, w = y.shape
        gh, gw, m, p = h // self.p, w // self.p, self.m, self.p
        z = y.unsqueeze(0).repeat(self.tp, 1, 1, 1).reshape(1, self.tp, 3, gh // m, m, p, gw // m, m, p)
        z = z.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * self.tp * p * p)
        return z, torch.tensor([[1, gh, gw]], device=y.device)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outs = []
        for y in pixel_values:
            flat, grid = self.patchify(y)
            outs.append(self.model(hidden_states=flat, grid_thw=grid).last_hidden_state)
        return torch.stack(outs)


class PatchLinear(nn.Module):
    """Drop-in for a non-overlapping ConvNd patch embedding (kernel == stride, no padding / dilation / groups):
    the same map written as reshape + one matmul. Shares the conv's weight/bias Parameters.

    Why (S16 profile, logs/S16_speed/profile_qwen2vl_vit.txt): in float32, cuDNN runs the input-gradient of
    Qwen's Conv3d patch embedding with a generic 3-D dgrad kernel taking 31.5 ms of a 144 ms VJP, while the
    equivalent 1024 x 1280 x 1176 matmul takes < 1 ms. Exact same function; only float summation order differs."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        ok = (tuple(conv.kernel_size) == tuple(conv.stride) and conv.groups == 1
              and all(p == 0 for p in conv.padding) and all(d == 1 for d in conv.dilation))
        if not ok:
            raise ValueError(f"not a non-overlapping patch conv: {conv}")
        self.k = tuple(conv.kernel_size)
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, (B, C), sp = len(self.k), x.shape[:2], x.shape[2:]
        g = [s // k for s, k in zip(sp, self.k)]
        if any(gi * k != s for gi, k, s in zip(g, self.k, sp)):
            raise ValueError(f"input {tuple(sp)} not divisible by kernel {self.k}")
        x = x.reshape([B, C] + [v for gi, k in zip(g, self.k) for v in (gi, k)])
        x = x.permute([0] + [2 + 2 * i for i in range(n)] + [1] + [3 + 2 * i for i in range(n)])
        y = nn.functional.linear(x.reshape(B, *g, -1), self.weight.reshape(self.weight.shape[0], -1), self.bias)
        return y.movedim(-1, 1).contiguous()


def _patch_convs_to_linear(model: nn.Module) -> int:
    n = 0
    for parent in list(model.modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, (nn.Conv2d, nn.Conv3d)):
                setattr(parent, cname, PatchLinear(child))
                n += 1
    return n


def _build(name: str, device: str, dtype, feature: str | None = None):
    spec = SPECS[name]
    sd = load_tensors(spec["dir"], spec["prefix"], spec["strip"])
    arch = spec["arch"]
    if arch == "clip_vision":
        tower = ClipVisionTower(spec["cfg"], feature=feature or "llava")
    elif arch == "eva_clip_vision":
        tower = EvaClipVisionTower(spec["cfg"])
    elif arch == "qwen2vl_vit":
        tower = Qwen2VisionTower(spec["dir"])
    else:
        raise NotImplementedError(f"arch {arch} not wired yet")

    missing, unexpected = tower.model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"{name}: unexpected keys {unexpected[:5]}")
    # CLIP registers a non-persistent position_ids buffer; ignore it.
    real_missing = [m for m in missing if "position_ids" not in m and "inv_freq" not in m]
    if real_missing:
        raise RuntimeError(f"{name}: missing keys {real_missing[:5]}")
    if _patch_convs_to_linear(tower.model) != 1:     # each tower has exactly one (patch-embedding) conv
        raise RuntimeError(f"{name}: expected exactly one patch-embedding conv")
    return tower.to(device=device, dtype=dtype).eval()


def build_tower(name: str, dtype=torch.float16, device="cuda", feature: str | None = None) -> nn.Module:
    """``feature`` only applies to CLIP towers ("llava" default, or "last")."""
    tower = _build(name, device, dtype, feature)
    for p in tower.parameters():
        p.requires_grad_(False)
    return tower
