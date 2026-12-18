"""PGD in the original 8-bit pixel space (identical update rule to the S3/R2 probe, scripts/s3_transfer_probe.py).

x01: (1, 3, H, W) in [0, 1] at native resolution; eps in [0, 1] units (= e/255).
Uniform random start in [-eps, eps] from torch.Generator(seed); step alpha = eps/4; sign-gradient
descent on `loss` (A-enc: mean token cosine to the clean features -> minimise; A-e2e: -mean CE ->
minimise); the final image is rounded to the uint8 grid.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

STEPS = 20


def to_grid(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.clamp(0, 1) * 255) / 255


def pgd(grad_fn, x01: torch.Tensor, eps: float, steps: int = STEPS, seed: int = 0):
    """grad_fn(x) -> (loss float, d loss / d x). Returns (uint8-grid image, [loss per step])."""
    alpha = eps / 4
    g = torch.Generator(device=x01.device).manual_seed(seed)
    delta = (torch.rand(x01.shape, generator=g, device=x01.device) * 2 - 1) * eps
    trace = []
    for _ in range(steps):
        loss, gr = grad_fn((x01 + delta).clamp(0, 1))
        trace.append(loss)
        delta = (delta - alpha * gr.sign()).clamp(-eps, eps)
    return to_grid(x01 + delta), trace


def random_sign(x01: torch.Tensor, eps: float, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device=x01.device).manual_seed(seed)
    return to_grid(x01 + eps * torch.sign(torch.randn(x01.shape, generator=g, device=x01.device)))


def enc_grad_fn(tower, pre, h0):
    """A-enc (Mei2025VEAttack): minimise mean per-token cosine between perturbed and clean tokens."""
    def fn(x):
        x = x.detach().requires_grad_(True)
        loss = F.cosine_similarity(tower(pre(x))[0].float(), h0, dim=-1).mean()
        (gr,) = torch.autograd.grad(loss, x)
        return float(loss), gr
    return fn


def e2e_grad_fn(model, questions, targets):
    """A-e2e (Schlarmann2024RobustCLIP-style, untargeted): maximise mean CE of the ground-truth token over
    the image's design questions; one question per backward (gradient accumulation), loss = -mean CE."""
    def fn(x):
        x = x.detach().requires_grad_(True)
        total = 0.0
        for q, t in zip(questions, targets):
            ce = F.cross_entropy(model.answer_logits(x, [q]), torch.tensor([t], device=x.device))
            (-ce / len(questions)).backward()
            total += float(ce)
        return -total / len(questions), x.grad.detach()
    return fn
