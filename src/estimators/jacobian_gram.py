"""Exact feature-space Gram matrix G = J J^T of the ORIGINAL-pixel-space Jacobian.

Let x01 be the original image in [0, 1] (native resolution, d = 3*H*W), and the
tower input be the affine map  x_in = R x01 + b  (resize/crop then normalise;
see data/preprocess.py). With J_in = d phi / d x_in (D x d_in) the Jacobian we
care about (perturbations live in original pixel space) is J = J_in R, hence

    G = J J^T = J_in (R R^T) J_in^T          (D x D)

J_in is obtained with D first-order VJPs at the (small) tower resolution and
R R^T is applied with one adjoint + one forward of the linear preprocessing, so
the 3M-column Jacobian is never materialised. From G, for ANY feature-space
linear map P (whitening, standardisation, projection):

    sigma_max(P J)^2 = lambda_max(P G P^T),     ||P J||_F^2 = tr(P G P^T),

and the condition number of the full-row-rank J is sqrt(lambda_max / lambda_min).
"""

from __future__ import annotations

import torch

from .spectral import ad_backend


def _linear_part(pre, w01: torch.Tensor) -> torch.Tensor:
    """R w: the preprocessing without the affine offset (mean subtraction)."""
    return pre(w01) - pre(torch.zeros_like(w01[:1]))


def gram_original_space(tower, pre, x01: torch.Tensor, feature_fn, batch: int = 32,
                        return_jin: bool = False):
    """Return G (D, D) float64 on CPU, plus diagnostics (incl. per-stage seconds).

    batch = 1 runs one plain VJP per row (no vmap); batch > 1 uses is_grads_batched (vmap over the
    backward). Same rows either way; only float summation order can differ."""
    import time
    dev = x01.device
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    t0 = time.time()
    with torch.no_grad():
        x_in0 = pre(x01)
    x_in = x_in0.detach().requires_grad_(True)
    with ad_backend():
        f = feature_fn(tower, x_in)
    D = f.numel()
    d_in = x_in.numel()
    Jin = torch.empty(D, d_in, device=dev, dtype=torch.float32)
    eye = torch.eye(D, device=dev, dtype=f.dtype)
    with ad_backend():
        for s in range(0, D, batch):
            e = eye[s:s + batch]
            if batch == 1:
                (g,) = torch.autograd.grad(f, x_in, grad_outputs=e[0], retain_graph=True)
            else:
                (g,) = torch.autograd.grad(f, x_in, grad_outputs=e, is_grads_batched=True,
                                           retain_graph=True)
            Jin[s:s + e.shape[0]] = g.reshape(e.shape[0], -1)
    del f
    sync()
    t1 = time.time()
    batch = max(batch, 16)        # the R R^T stage below is cheap linear preprocessing: keep it batched
    # H = (R R^T) J_in^T, computed row-block by row-block:  R^T via autograd of the
    # linear preprocessing, then R forward.
    H = torch.empty_like(Jin)
    z = torch.zeros_like(x01, requires_grad=True)
    lin = _linear_part(pre, z)
    for s in range(0, D, batch):
        gb = Jin[s:s + batch].reshape((-1,) + tuple(x_in.shape))
        (rt,) = torch.autograd.grad(lin, z, grad_outputs=gb, is_grads_batched=True,
                                    retain_graph=True)                     # R^T g
        with torch.no_grad():
            rr = _linear_part(pre, rt.reshape((-1,) + tuple(x01.shape[1:])))
        H[s:s + gb.shape[0]] = rr.reshape(gb.shape[0], -1)
    # float64 accumulation over column blocks (identical to Jin.double() @ H.double().T, but never holds
    # full float64 copies on the GPU: for qwen2vl_vit at 448^2 those are 2 x 6.2 GB and spill into host RAM)
    G = torch.zeros(D, D, device=dev, dtype=torch.float64)
    cols = max(1, (1 << 26) // D)
    for c in range(0, Jin.shape[1], cols):
        G += Jin[:, c:c + cols].double() @ H[:, c:c + cols].double().T
    del H
    G = 0.5 * (G + G.T)
    sync()
    out = {"G": G.cpu(), "D": D, "d_in": d_in, "d_orig": x01.numel(),
           "seconds": {"jin": t1 - t0, "rrt_and_accumulate": time.time() - t1}}
    if return_jin:
        out["Jin"] = Jin
    return out


def spectral_summary(G: torch.Tensor, P: torch.Tensor | None = None) -> dict:
    """sigma_max, Frobenius, condition number and top left vector of P J."""
    M = G if P is None else P @ G @ P.T
    ev, U = torch.linalg.eigh(M.double())
    ev = ev.clamp_min(0)
    lmax, lmin = float(ev[-1]), float(ev[0])
    return {
        "sigma_max": lmax ** 0.5,
        "frobenius": float(ev.sum()) ** 0.5,
        "cond": (lmax / lmin) ** 0.5 if lmin > 0 else float("inf"),
        "sigma1_over_frob": (lmax / max(float(ev.sum()), 1e-300)) ** 0.5,
        "eff_rank": float(ev.sum() ** 2 / (ev ** 2).sum()),
        "u1": U[:, -1].float(),
    }
