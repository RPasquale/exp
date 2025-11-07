"""
Bayesian Optimization utilities for hyperparameter search.

Implements Gaussian Process (GP) regression with RBF kernel
and Expected Improvement (EI) acquisition function.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


class RBFKernelARD(nn.Module):
    """RBF kernel with Automatic Relevance Determination (ARD)."""
    def __init__(self, dim: int, device=None):
        super().__init__()
        if device is None:
            device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.log_ls = nn.Parameter(torch.zeros(dim, device=device))
        self.log_sf = nn.Parameter(torch.zeros((), device=device))

    def forward(self, X: Tensor, Y: Tensor) -> Tensor:
        inv_l2 = torch.exp(-2.0 * self.log_ls)
        diff = X.unsqueeze(1) - Y.unsqueeze(0)
        scaled = diff * torch.sqrt(inv_l2)
        sq = (scaled * scaled).sum(-1)
        sf2 = torch.exp(2.0 * self.log_sf)
        return sf2 * torch.exp(-0.5 * sq)


class TinyGP(nn.Module):
    """Lightweight Gaussian Process for Bayesian Optimization."""
    def __init__(self, dim: int, jitter: float = 1e-6, device=None):
        super().__init__()
        if device is None:
            device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.k = RBFKernelARD(dim, device=device)
        self.log_sn = nn.Parameter(torch.tensor(-2.0, device=device))
        self.jitter = jitter
        self._fit_cache = None

    def nll(self, X: Tensor, y: Tensor) -> Tensor:
        """Negative log-likelihood for GP."""
        N = X.size(0)
        K = self.k(X, X)
        sn2 = torch.exp(2.0 * self.log_sn)
        K = K + (sn2 + self.jitter) * torch.eye(N, device=X.device)
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), L).squeeze(-1)
        return 0.5 * y.dot(alpha) + L.diag().log().sum() + 0.5 * N * math.log(2*math.pi)

    def fit(self, X: Tensor, y: Tensor, steps=150, lr=0.05):
        """Fit GP to data."""
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        y_std = (y - y.mean()) / (y.std().clamp_min(1e-8))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = self.nll(X, y_std)
            loss.backward()
            opt.step()
        # Cache final for posterior
        N = X.size(0)
        K = self.k(X, X)
        sn2 = torch.exp(2.0 * self.log_sn)
        K = K + (sn2 + self.jitter) * torch.eye(N, device=X.device)
        L = torch.linalg.cholesky(K)
        y0 = (y - y.mean()) / (y.std().clamp_min(1e-8))
        alpha = torch.cholesky_solve(y0.unsqueeze(-1), L).squeeze(-1)
        self._fit_cache = (X.detach(), y.detach(), L.detach(), alpha.detach(), y.mean().detach(), y.std().detach())

    def posterior(self, Xs: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute posterior mean and variance."""
        X, y, L, alpha, y_mean, y_std = self._fit_cache
        Kxs = self.k(X, Xs)
        mu_std = Kxs.T @ alpha
        v = torch.linalg.solve_triangular(L, Kxs, upper=False)
        kss = self.k(Xs, Xs).diagonal()
        var_std = (kss - (v*v).sum(0)).clamp_min(1e-12)
        mu = y_mean + y_std * mu_std
        var = (y_std**2) * var_std
        return mu, var


def ei(mu: Tensor, var: Tensor, best: float) -> Tensor:
    """Expected Improvement acquisition function."""
    std = var.clamp_min(1e-12).sqrt()
    z = (best - mu) / std
    normal = torch.distributions.Normal(torch.tensor(0., device=mu.device), torch.tensor(1., device=mu.device))
    return (best - mu) * normal.cdf(z) + std * torch.exp(normal.log_prob(z))


def acq_opt(fun, dim: int, starts=64, steps=120, lr=0.05, device=None) -> Tensor:
    """Optimize acquisition function using multi-start gradient ascent."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    Z = nn.Parameter(torch.logit(torch.rand(starts, dim, device=device).clamp(1e-4, 1-1e-4)))
    opt = torch.optim.Adam([Z], lr=lr)
    best_val, best_u = -1e18, None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        U = torch.sigmoid(Z)
        val = fun(U)
        loss = -val.mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            v, i = val.max(dim=0)
            if float(v.item()) > best_val:
                best_val, best_u = float(v.item()), U[i:i+1].clone()
    return best_u.squeeze(0)

