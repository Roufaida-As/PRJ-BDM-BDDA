"""
loss.py — Clinical Pattern Loss (CPLoss)
MedAttnAID · Sprint 3

Implements Algorithm 2 exactly:
    L_CP = λ_fidelity · L_fidelity_norm
         + λ_pattern  · L_pattern_norm
         + λ_trend    · L_trend_norm

Components
----------
L_fidelity : point-wise MSE                    (Eq. 15)
L_pattern  : gradient sign mismatch rate        (Eq. 13)
L_trend    : sliding-window slope MAE           (Eq. 14)

All three are min-max normalised using statistics precomputed on the
training set before training begins
"""

import torch
import torch.nn as nn
from typing import Optional


class CPLoss(nn.Module):
    """
    Clinical Pattern Loss

    Parameters
    ----------
    lambda_fidelity : float   weight for fidelity term  (default 0.3)
    lambda_pattern  : float   weight for pattern term   (default 0.3)
    lambda_trend    : float   weight for trend term     (default 0.4)
    window_size     : int     sliding window for trend  (default 20)
    step_size       : int     stride for trend windows  (default 10)

    Normalization statistics (set via set_norm_stats or constructor):
        pattern_min / pattern_max
        trend_min   / trend_max
        fidelity_min / fidelity_max

    Call compute_norm_stats(dataloader, model) once before training to
    populate these from the training set.
    """

    # defaults from Algorithm 2 comments
    _DEFAULT_STATS = dict(
        pattern_min=0.0404,      pattern_max=1.5859,
        trend_min=0.000018451,   trend_max=0.00083290,
        fidelity_min=0.00000013287, fidelity_max=0.00015482,
    )

    def __init__(
        self,
        lambda_fidelity: float = 0.3,
        lambda_pattern:  float = 0.3,
        lambda_trend:    float = 0.4,
        window_size: int = 20,
        step_size:   int = 10,
        pattern_min:  Optional[float] = None,
        pattern_max:  Optional[float] = None,
        trend_min:    Optional[float] = None,
        trend_max:    Optional[float] = None,
        fidelity_min: Optional[float] = None,
        fidelity_max: Optional[float] = None,
    ):
        super().__init__()

        self.lambda_fidelity = lambda_fidelity
        self.lambda_pattern  = lambda_pattern
        self.lambda_trend    = lambda_trend
        self.window_size     = window_size
        self.step_size       = step_size

        # Normalization statistics — use defaults until overridden
        self.set_norm_stats(
            pattern_min  = pattern_min  if pattern_min  is not None else self._DEFAULT_STATS["pattern_min"],
            pattern_max  = pattern_max  if pattern_max  is not None else self._DEFAULT_STATS["pattern_max"],
            trend_min    = trend_min    if trend_min    is not None else self._DEFAULT_STATS["trend_min"],
            trend_max    = trend_max    if trend_max    is not None else self._DEFAULT_STATS["trend_max"],
            fidelity_min = fidelity_min if fidelity_min is not None else self._DEFAULT_STATS["fidelity_min"],
            fidelity_max = fidelity_max if fidelity_max is not None else self._DEFAULT_STATS["fidelity_max"],
        )

    def set_norm_stats(
        self,
        pattern_min:  float,
        pattern_max:  float,
        trend_min:    float,
        trend_max:    float,
        fidelity_min: float,
        fidelity_max: float,
    ):
        """Update normalisation bounds (call after compute_norm_stats)."""
        self.pattern_min  = pattern_min
        self.pattern_max  = pattern_max
        self.trend_min    = trend_min
        self.trend_max    = trend_max
        self.fidelity_min = fidelity_min
        self.fidelity_max = fidelity_max

    # ── individual loss terms ─────────────────────────────────────────────────

    @staticmethod
    def fidelity_loss(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """
        Point-wise MSE (Equation 15).
        x, x_hat : (B, L, f)
        Returns scalar.
        """
        return ((x - x_hat) ** 2).mean()

    @staticmethod
    def pattern_loss(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """
        Gradient sign mismatch rate (Equation 13).
        Computed along the time dimension, averaged over batch and features.
        x, x_hat : (B, L, f)
        Returns scalar.
        """
        # temporal gradients: shape (B, L-1, f)
        grad_x     = x[:, 1:, :]     - x[:, :-1, :]
        grad_x_hat = x_hat[:, 1:, :] - x_hat[:, :-1, :]

        sign_x     = torch.sign(grad_x)
        sign_x_hat = torch.sign(grad_x_hat)

        # mismatch per position: |sign(x) - sign(x_hat)| ∈ {0, 1, 2}
        # normalise to [0,1] per position by dividing by 2
        mismatch = (sign_x - sign_x_hat).abs() / 2.0   # (B, L-1, f)
        return mismatch.mean()

    @staticmethod
    def trend_loss(
        x: torch.Tensor,
        x_hat: torch.Tensor,
        window_size: int = 20,
        step_size:   int = 10,
    ) -> torch.Tensor:
        """
        Sliding-window slope MAE (Equation 14).
        x, x_hat : (B, L, f)
        Returns scalar.
        """
        B, L, f = x.shape
        device = x.device

        # Pre-build time index and denominator (shared across windows/batch)
        t      = torch.arange(window_size, dtype=torch.float32, device=device)
        t_mean = (window_size - 1) / 2.0
        t_diff = t - t_mean                                   # (W,)
        denom  = (t_diff ** 2).sum()                          # scalar

        starts = range(0, L - window_size + 1, step_size)
        slope_diffs = []

        for start in starts:
            end = start + window_size

            win_x     = x[:, start:end, :]       # (B, W, f)
            win_x_hat = x_hat[:, start:end, :]   # (B, W, f)

            # means per window
            y_mean_x     = win_x.mean(dim=1, keepdim=True)      # (B,1,f)
            y_mean_x_hat = win_x_hat.mean(dim=1, keepdim=True)

            # numerator: Σ (t_i - t_mean)(y_i - y_mean)
            t_b = t_diff.view(1, window_size, 1)                 # broadcast

            numer_x     = (t_b * (win_x     - y_mean_x)).sum(dim=1)   # (B,f)
            numer_x_hat = (t_b * (win_x_hat - y_mean_x_hat)).sum(dim=1)

            m_x     = numer_x     / denom      # (B, f)
            m_x_hat = numer_x_hat / denom      # (B, f)

            slope_diffs.append((m_x - m_x_hat).abs())   # (B, f)

        if not slope_diffs:
            return torch.tensor(0.0, device=device)

        # mean over windows, batch, features
        return torch.stack(slope_diffs, dim=0).mean()

    # ── normalisation helper ──────────────────────────────────────────────────

    @staticmethod
    def _minmax_norm(value: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
        """Clamp-safe min-max normalisation to [0, 1]."""
        denom = vmax - vmin
        if denom == 0:
            return torch.zeros_like(value)
        return (value - vmin) / denom

    # ── combined loss ─────────────────────────────────────────────────────────

    def forward(
        self,
        x:     torch.Tensor,
        x_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute L_CP (Equation 12).

        Parameters
        ----------
        x     : Tensor (B, L, f)  original windows
        x_hat : Tensor (B, L, f)  reconstructed windows

        Returns
        -------
        L_CP  : scalar Tensor
        """
        l_fid  = self.fidelity_loss(x, x_hat)
        l_pat  = self.pattern_loss(x, x_hat)
        l_trd  = self.trend_loss(x, x_hat, self.window_size, self.step_size)

        l_fid_n = self._minmax_norm(l_fid, self.fidelity_min, self.fidelity_max)
        l_pat_n = self._minmax_norm(l_pat, self.pattern_min,  self.pattern_max)
        l_trd_n = self._minmax_norm(l_trd, self.trend_min,    self.trend_max)

        l_cp = (
            self.lambda_fidelity * l_fid_n
            + self.lambda_pattern  * l_pat_n
            + self.lambda_trend    * l_trd_n
        )
        return l_cp

    # ── statistics pre-computation ────────────────────────────────────────────

    @torch.no_grad()
    def compute_norm_stats(self, dataloader, model, device="cpu"):
        """
        Pre-compute normalization statistics from the training DataLoader.
        Call this ONCE before training; it updates self in place.

        Parameters
        ----------
        dataloader : DataLoader yielding (x,) or x batches of shape (B, L, f)
        model      : TAAE  (used only to get reconstructions)
        device     : str
        """
        model.eval()
        fid_vals, pat_vals, trd_vals = [], [], []

        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch
            x = x.to(device)

            x_hat, _ = model(x)

            fid_vals.append(self.fidelity_loss(x, x_hat).item())
            pat_vals.append(self.pattern_loss(x, x_hat).item())
            trd_vals.append(self.trend_loss(x, x_hat, self.window_size, self.step_size).item())

        self.set_norm_stats(
            pattern_min  = min(pat_vals),
            pattern_max  = max(pat_vals),
            trend_min    = min(trd_vals),
            trend_max    = max(trd_vals),
            fidelity_min = min(fid_vals),
            fidelity_max = max(fid_vals),
        )
        print(
            f"[CPLoss] Norm stats updated from {len(fid_vals)} batches:\n"
            f"  fidelity : [{self.fidelity_min:.6e}, {self.fidelity_max:.6e}]\n"
            f"  pattern  : [{self.pattern_min:.4f}, {self.pattern_max:.4f}]\n"
            f"  trend    : [{self.trend_min:.6e}, {self.trend_max:.6e}]"
        )
        return self


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    from model import TAAE

    B, L, f = 8, 100, 2
    x     = torch.rand(B, L, f)
    model = TAAE(input_dim=f, window_len=L)
    x_hat, _ = model(x)

    loss_fn = CPLoss()
    loss = loss_fn(x, x_hat)
    print(f"CPLoss : {loss.item():.6f}")
    assert loss.item() >= 0, "loss must be non-negative"
    print("CPLoss OK")
