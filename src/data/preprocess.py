"""Differentiable preprocessing from the ORIGINAL 8-bit pixel space.

The attack space is the original image scaled to [0, 1] (x01 = uint8 / 255),
at its native resolution. Every tower sees x01 + delta through its own
resize / crop / normalise operator, so a single perturbation is shared by all
models and the budget ||delta||_inf <= eps/255 is defined once, in 8-bit units.

``TorchPreprocess`` mirrors ``ClipPreprocess`` (PIL bicubic) with
``F.interpolate(mode="bicubic", antialias=True)``; the discrepancy against the
PIL pipeline is measured in tests/test_preprocess.py rather than assumed zero.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def to_x01(img_uint8: np.ndarray, device="cuda", dtype=torch.float32) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).unsqueeze(0)
    return (x.to(device=device, dtype=dtype) / 255.0)


class TorchPreprocess:
    def __init__(self, size: int, crop: bool = False, mean=_CLIP_MEAN, std=_CLIP_STD):
        self.size = size
        self.crop = crop
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x01.shape
        if self.crop:
            # HF shortest-edge semantics: long edge = int(size * long / short)
            nh, nw = (self.size, int(self.size * w / h)) if h <= w else (int(self.size * h / w), self.size)
            y = F.interpolate(x01, size=(nh, nw), mode="bicubic", antialias=True,
                              align_corners=False)
            top, left = (nh - self.size) // 2, (nw - self.size) // 2
            y = y[..., top:top + self.size, left:left + self.size]
        else:
            y = F.interpolate(x01, size=(self.size, self.size), mode="bicubic",
                              antialias=True, align_corners=False)
        mean = self.mean.to(y.device, y.dtype)
        std = self.std.to(y.device, y.dtype)
        return (y - mean) / std


def preprocess_for(spec_preproc: dict) -> TorchPreprocess:
    return TorchPreprocess(spec_preproc["size"], crop=spec_preproc["crop"],
                           mean=tuple(spec_preproc["mean"]), std=tuple(spec_preproc["std"]))
