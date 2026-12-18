"""Feature-space whitening estimators (calibration data only; never test images).

All return a symmetric matrix P (D x D) and the mean mu; the whitened feature is
z = P (f - mu). Variants are defined here once so that the audit and every
downstream script use identical definitions.
"""

from __future__ import annotations

import torch


def _cov(X: torch.Tensor):
    X = X.double()
    mu = X.mean(0)
    Xc = X - mu
    n = Xc.shape[0]
    S = Xc.T @ Xc / n
    return S, mu, Xc, n


def ledoit_wolf(X: torch.Tensor):
    """Ledoit-Wolf (2004) shrinkage towards (tr S / D) I. Returns (C, mu, alpha)."""
    S, mu, Xc, n = _cov(X)
    D = S.shape[0]
    m = torch.trace(S) / D
    delta2 = float(((S - m * torch.eye(D, dtype=S.dtype, device=S.device)) ** 2).sum())
    norms4 = float((Xc.pow(2).sum(1) ** 2).sum())
    beta_bar2 = (norms4 - n * float((S ** 2).sum())) / n ** 2
    beta2 = min(beta_bar2, delta2)
    a = beta2 / delta2 if delta2 > 0 else 1.0
    C = (1 - a) * S + a * m * torch.eye(D, dtype=S.dtype, device=S.device)
    return C, mu, a


def inv_sqrt(C: torch.Tensor, rank: int | None = None):
    ev, V = torch.linalg.eigh(C.double())
    ev = ev.clamp_min(0)
    if rank is not None:
        # projector-whitening onto the top-r principal subspace (rank-r P)
        ev, V = ev[-rank:], V[:, -rank:]
    return (V * ev.rsqrt()) @ V.T


def make_variant(X: torch.Tensor, kind: str, **kw):
    """kind in {raw, std, zca_lw, zca_ridge, pca_r}. Returns dict(P, mu, info)."""
    D = X.shape[1]
    if kind == "raw":
        return {"P": torch.eye(D, dtype=torch.float64), "mu": X.double().mean(0), "info": {}}
    if kind == "std":
        sd = X.double().std(0).clamp_min(1e-12)
        return {"P": torch.diag(1 / sd), "mu": X.double().mean(0), "info": {}}
    if kind == "zca_lw":
        C, mu, a = ledoit_wolf(X)
        return {"P": inv_sqrt(C), "mu": mu, "info": {"lw_alpha": a}}
    if kind == "zca_ridge":
        S, mu, _, _ = _cov(X)
        lam = kw["alpha"] * float(torch.trace(S)) / D
        C = S + lam * torch.eye(D, dtype=S.dtype)
        return {"P": inv_sqrt(C), "mu": mu, "info": {"ridge": lam, "alpha": kw["alpha"]}}
    if kind == "pca_r":
        C, mu, a = ledoit_wolf(X)
        return {"P": inv_sqrt(C, rank=kw["rank"]), "mu": mu, "info": {"rank": kw["rank"]}}
    raise ValueError(kind)


def heldout_whiteness(P: torch.Tensor, mu: torch.Tensor, Xval: torch.Tensor) -> dict:
    """How close to identity is the covariance of whitened HELD-OUT features?"""
    Z = (Xval.double() - mu) @ P.T
    C = Z.T @ Z / Z.shape[0]
    D = C.shape[0]
    ev = torch.linalg.eigvalsh(C)
    return {"rel_fro_dev_from_I": float((C - torch.eye(D, dtype=C.dtype)).norm() / D ** 0.5),
            "eig_max": float(ev[-1]), "eig_min": float(ev[0]),
            "eig_median": float(ev.median())}
