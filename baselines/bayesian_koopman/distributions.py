"""Matrix-Normal / Inverse-Wishart (MNIW) prior over the Koopman operator, plus the
numerically-safe linear algebra helpers it depends on.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.transpose(-1, -2))


def safe_cholesky(A: torch.Tensor, eps: float = 1e-8, max_tries: int = 6, factor: float = 10.0):
    """Cholesky factorization that repairs non-SPD input via jitter, falling back to an
    eigenvalue clamp for any batch elements jitter alone can't fix.

    Returns:
        L: Cholesky factor (lower-triangular) of the repaired matrix.
        A_spd: the SPD matrix actually factorized.
        added_jitter: per-batch scalar jitter that was finally added.
    """
    A = _sym(A)
    *batch_shape, D, _ = A.shape
    I = torch.eye(D, device=A.device, dtype=A.dtype).expand(*batch_shape, D, D)

    jitter = torch.full(batch_shape or (1,), eps, device=A.device, dtype=A.dtype)
    L, info = torch.linalg.cholesky_ex(A + jitter[..., None, None] * I)
    bad = info > 0

    tries = 0
    while bad.any() and tries < max_tries:
        jitter[bad] *= factor
        L, info = torch.linalg.cholesky_ex(A + jitter[..., None, None] * I)
        bad = info > 0
        tries += 1

    if bad.any():
        A_fix = A.clone()
        idx = bad.nonzero(as_tuple=False)
        for i in idx:
            key = tuple(i.tolist())
            w, v = torch.linalg.eigh(_sym(A_fix[key]))
            w = w.clamp_min(eps)
            A_fix[key] = _sym((v * w.unsqueeze(-2)) @ v.transpose(-2, -1))
            jitter[key[:-2] if len(key) > 2 else ()] = 0.0
        L = torch.linalg.cholesky(A_fix)
        return L, A_fix, jitter

    A_spd = _sym(L @ L.transpose(-2, -1))
    return L, A_spd, jitter


class MNIWPrior(nn.Module):
    """Matrix-Normal / Inverse-Wishart prior over a linear map **K** and noise covariance **Sigma**
    (conjugate Bayesian linear regression with unknown noise):

        K | Sigma ~ MN(M, Sigma, V)
        Sigma     ~ IW(Psi, nu)

    where M in R^(d_out x d_in), V in R^(d_in x d_in) (V > 0), Psi in R^(d_out x d_out)
    (Psi > 0), nu > d_out - 1. Hyperparameters are stored unconstrained and mapped through
    softplus/Cholesky reparameterizations to enforce these constraints, then learned by
    gradient descent jointly with the rest of the model.

    ``posterior`` computes the closed-form posterior given a batch of paired data (X, Y),
    and ``posterior_predictive`` gives the Gaussian-approximate predictive mean/covariance.
    """

    def __init__(self, d_out: int, d_in: int, init_scale: float = 1.0):
        super().__init__()
        self.d_out = d_out
        self.d_in = d_in

        self.M_param = nn.Parameter(torch.zeros(d_out, d_in))
        self.raw_L_V = nn.Parameter(init_scale * torch.eye(d_in))
        self.raw_L_Psi = nn.Parameter(init_scale * torch.eye(d_out))
        self.raw_log_tau = nn.Parameter(torch.tensor(0.0))
        self.raw_nu = nn.Parameter(torch.tensor(50.0))  # nu > d_out - 1 via softplus below

    @staticmethod
    def _tril_to_pd(raw_L: torch.Tensor) -> torch.Tensor:
        """Unconstrained lower-triangular -> PD matrix via softplus on the diagonal
        (Cholesky parameterization), then L @ L^T.
        """
        L = torch.tril(raw_L)
        diag = torch.diagonal(L, 0, -2, -1)
        L = L - torch.diag_embed(diag) + torch.diag_embed(F.softplus(diag))
        return L @ L.transpose(-1, -2)

    @property
    def tau(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_log_tau) + 1e-6

    @property
    def M(self) -> torch.Tensor:
        return self.M_param

    @property
    def V(self) -> torch.Tensor:
        return self._tril_to_pd(self.raw_L_V) / self.tau

    @property
    def Psi(self) -> torch.Tensor:
        return self._tril_to_pd(self.raw_L_Psi) / self.tau

    @property
    def nu(self) -> torch.Tensor:
        return self.d_out + F.softplus(self.raw_nu)

    def posterior(self, X: torch.Tensor, Y: torch.Tensor):
        """Closed-form MNIW posterior given paired observations.

        X, Y of shape (N, d) -> single-task posterior.
        X, Y of shape (T, N, d) -> batched posterior over T independent tasks.

        Returns (M_n, V_n, nu_n, Psi_n), each with a leading task dim in the batched case.
        """
        if X.dim() == 2 and Y.dim() == 2:
            N = X.shape[0]
            MV = self.M @ self.V
            MVMt = MV @ self.M.transpose(-2, -1)

            S_yx = Y.transpose(-2, -1) @ X + MV
            S_xx = X.transpose(-2, -1) @ X + self.V
            S_yy = Y.transpose(-2, -1) @ Y + MVMt
            S_xx, S_yy = _sym(S_xx), _sym(S_yy)

            L_Vn, V_n, _ = safe_cholesky(S_xx, eps=1e-8)
            M_n = torch.cholesky_solve(S_yx.transpose(-2, -1), L_Vn).transpose(-2, -1)

            nu_n = self.nu + N
            Psi_n = _sym(self.Psi + S_yy - S_yx @ M_n.transpose(-2, -1))
            _, Psi_n, _ = safe_cholesky(Psi_n, eps=1e-8)
            return M_n, V_n, nu_n, Psi_n

        if X.dim() == 3 and Y.dim() == 3:
            T, N, _ = X.shape
            MV = self.M @ self.V
            MVMt = MV @ self.M.transpose(-2, -1)

            S_yx = torch.einsum("tnd,tni->tdi", Y, X) + MV.unsqueeze(0)
            S_xx = torch.einsum("tni,tnj->tij", X, X) + self.V.unsqueeze(0)
            S_yy = torch.einsum("tnd,tnf->tdf", Y, Y) + MVMt.unsqueeze(0)
            S_xx, S_yy = _sym(S_xx), _sym(S_yy)

            L_Vn, V_n, _ = safe_cholesky(S_xx, eps=1e-8)
            M_n = torch.cholesky_solve(S_yx.transpose(-2, -1), L_Vn).transpose(-2, -1)

            nu_n = (self.nu + N).repeat(T)
            Psi_n = _sym(self.Psi.unsqueeze(0) + S_yy - S_yx @ M_n.transpose(-2, -1))
            _, Psi_n, _ = safe_cholesky(Psi_n, eps=1e-8)
            return M_n, V_n, nu_n, Psi_n

        raise ValueError("X, Y must be rank-2 (N,d) or rank-3 (T,N,d)")

    def posterior_predictive(
        self,
        x: torch.Tensor,  # (T, d_in)
        M_n: torch.Tensor,  # (T, d_out, d_in)
        V_n: torch.Tensor,  # (T, d_in, d_in)
        nu_n: torch.Tensor,  # (T,)
        Psi_n: torch.Tensor,  # (T, d_out, d_out)
        *,
        x_cov: torch.Tensor | None = None,  # (T, d_in, d_in), optional input covariance
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gaussian approximation to the Student-t predictive of the posterior.

        Sigma = Psi_n / (nu_n - d_out - 1) * (1 + x^T V_n^-1 x + tr(V_n^-1 x_cov)).
        The trace term propagates input (state-embedding) uncertainty through the map.
        """
        d_out = self.d_out
        mu = torch.matmul(x.unsqueeze(1), M_n.transpose(-2, -1)).squeeze(1)  # (T, d_out)

        L, _, _ = safe_cholesky(V_n, eps=1e-8)
        sol = torch.cholesky_solve(x.unsqueeze(-1), L)  # (T, d_in, 1)
        quad = torch.matmul(x.unsqueeze(1), sol).squeeze(-1).squeeze(-1)  # (T,)

        trace_term = 0.0
        if x_cov is not None:
            Vinv_xcov = torch.cholesky_solve(x_cov, L)
            trace_term = Vinv_xcov.diagonal(dim1=-2, dim2=-1).sum(-1)

        base = (1.0 + quad + trace_term).unsqueeze(-1).unsqueeze(-1)
        denom = (nu_n - d_out - 1.0).clamp(min=1.0).unsqueeze(-1).unsqueeze(-1)

        _, Psi_fix, _ = safe_cholesky(_sym(Psi_n), eps=1e-8)
        Sigma = Psi_fix * base / denom
        return mu, Sigma


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, Sigma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Average negative log-likelihood of `y` under MVN(mu, Sigma).

    y, mu: (..., D). Sigma: (..., D, D). A small diagonal jitter is added for stability.
    """
    D = y.shape[-1]
    Sigma = Sigma + eps * torch.eye(D, device=Sigma.device)

    diff = (y - mu).unsqueeze(-1)
    inv_Sigma = torch.linalg.inv(Sigma)
    quad = torch.matmul(diff.transpose(-2, -1), torch.matmul(inv_Sigma, diff)).squeeze(-1).squeeze(-1)
    logdet = torch.linalg.slogdet(Sigma).logabsdet

    return 0.5 * (logdet + quad + D * torch.log(torch.tensor(2.0 * torch.pi, device=y.device))).mean()
