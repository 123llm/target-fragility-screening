"""Matrix-free spectral estimators for the input-Jacobian of a vision tower.

Notation
--------
For one image, let ``phi(x)`` be the (optionally post-processed) feature vector
of a frozen vision tower and ``J = d phi / d x`` its Jacobian (D x d, with D the
feature dimension and d the number of input pixels). A feature-space linear
post-map ``z = P^T (f - mu)`` (e.g. a whitening matrix) is handled by passing
``post``; the Jacobian is then ``P^T J`` automatically.

What is computed, and how (all verified in tests/test_spectral_estimators.py)
--------------------------------------------------------------------------
* ``top_singular``  : the top-k singular triplets of J by block power
  (subspace) iteration on J^T J. Each iteration costs k JVPs + k VJPs.
  sigma_max(J) is the first value. sigma_max alone is an operator norm, NOT a
  condition number. J is D x d with D << d; when it has full row rank its
  2-norm condition number is sigma_1 / sigma_D (computed exactly from the
  Gram matrix in jacobian_gram.py). The two are different quantities and are
  audited separately.
* ``hutchinson_frobenius`` : unbiased estimate of ||J||_F^2 = E_u ||J^T u||^2
  with u ~ N(0, I_D). Hutchinson gives the TRACE of J J^T, never sigma_max.
* ``dense_jacobian`` : D VJPs; reference only.

Kernel constraint established by running it (S3)
------------------------------------------------
The default efficient SDPA kernel implements neither forward-mode AD nor
double backward. Inside ``sdpa_kernel(SDPBackend.MATH)`` both work, and the
adjoint identity <J^T (J v), v> = ||J v||^2 holds to 1e-4 relative on both the
EVA-CLIP ViT-g and the CLIP ViT-L towers (scripts/s3_check_autodiff.py). All
derivative calls below therefore run under the MATH backend.

Central finite differences were tried and rejected: in float32 on a 150k-dim
input the useful step window is narrow and direction dependent (relative error
> 300% for a random unit direction at eps=1e-4), so FD is not used.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


@contextmanager
def ad_backend():
    with sdpa_kernel(SDPBackend.MATH):
        yield


def pooled_feature(tower, x: torch.Tensor) -> torch.Tensor:
    """Default phi(x): mean over tokens of the tower's returned hidden states."""
    h = tower(x)[0]
    return h.float().mean(0)


def make_phi(tower, post=None, feature_fn=None):
    """Return x -> phi(x) as a pure function of x (needed for torch.func.jvp)."""
    feat = feature_fn if feature_fn is not None else pooled_feature

    def phi(x):
        f = feat(tower, x)
        return post(f) if post is not None else f

    return phi


def jvp(phi, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    with ad_backend():
        _, out = torch.func.jvp(phi, (x.detach(),), (v,))
    return out.detach()


def vjp(phi, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    xr = x.detach().requires_grad_(True)
    with ad_backend():
        f = phi(xr)
        (g,) = torch.autograd.grad(outputs=f, inputs=xr, grad_outputs=u)
    return g.detach()


def top_singular(phi, x: torch.Tensor, k: int = 1, n_iter: int = 30, tol: float = 1e-4,
                 seed: int = 0):
    """Top-k singular values / right vectors of J by subspace iteration on J^T J.

    Returns dict with ``sigma`` (k,), ``V`` (k, *x.shape) right singular vectors
    (unit norm, input space), ``U`` (k, D) left singular vectors, ``iters`` and
    ``rel_change`` (last relative change of sigma, a convergence diagnostic).
    """
    g = torch.Generator(device=x.device).manual_seed(seed)
    V = torch.randn((k,) + tuple(x.shape), device=x.device, generator=g, dtype=x.dtype)
    V = _orthonormalize(V)
    JV = torch.stack([jvp(phi, x, V[i]) for i in range(k)])              # (k, D)
    sigma_prev = None
    rel = float("inf")
    it = 0
    for it in range(1, n_iter + 1):
        W = torch.stack([vjp(phi, x, JV[i]) for i in range(k)])          # (k, *x) = J^T J V
        V = _orthonormalize(W)
        JV = torch.stack([jvp(phi, x, V[i]) for i in range(k)])
        # Rayleigh-Ritz in the current subspace
        G = JV.double() @ JV.double().T                                  # (k, k)
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
        sigma = evals.clamp_min(0).sqrt()
        R = evecs.to(V.dtype)
        V = torch.einsum("ij,i...->j...", R, V)
        JV = R.T @ JV
        if sigma_prev is not None:
            rel = float(((sigma - sigma_prev).abs() / sigma.clamp_min(1e-30)).max())
            if rel < tol:
                break
        sigma_prev = sigma
    U = JV / sigma.to(JV.dtype).clamp_min(1e-30)[:, None]
    return {"sigma": sigma.float().cpu(), "V": V, "U": U, "iters": it, "rel_change": rel}


def _orthonormalize(V: torch.Tensor) -> torch.Tensor:
    k = V.shape[0]
    flat = V.reshape(k, -1).double()
    q, _ = torch.linalg.qr(flat.T)
    return q.T.to(V.dtype).reshape(V.shape)


def hutchinson_frobenius(phi, x: torch.Tensor, n_probe: int = 32, seed: int = 0):
    """Estimate ||J||_F^2 = E ||J^T u||^2, u ~ N(0, I_D). Returns (mean, s.e., n)."""
    D = phi(x.detach()).numel()
    g = torch.Generator(device=x.device).manual_seed(seed)
    vals = []
    for _ in range(n_probe):
        u = torch.randn(D, device=x.device, generator=g)
        vals.append(float((vjp(phi, x, u) ** 2).sum()))
    t = torch.tensor(vals, dtype=torch.float64)
    return float(t.mean()), float(t.std() / max(len(vals) ** 0.5, 1)), len(vals)


def dense_jacobian(phi, x: torch.Tensor) -> torch.Tensor:
    """Reference dense Jacobian (D, d). Costs D backward passes."""
    xr = x.detach().requires_grad_(True)
    with ad_backend():
        f = phi(xr)
        D = f.numel()
        J = torch.zeros(D, x.numel(), device=x.device)
        for i in range(D):
            (gr,) = torch.autograd.grad(f[i], xr, retain_graph=(i < D - 1))
            J[i] = gr.reshape(-1)
    return J
