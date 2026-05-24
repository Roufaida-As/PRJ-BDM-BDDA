"""
model.py — Temporal Attention Autoencoder (TAAE)
MedAttnAID · Sprint 3

Architecture (Algorithm 1):
  Encoder : BiLSTM(64) → Dropout(0.2) → BiLSTM(32) → Dropout(0.2)
  Attention: additive (Bahdanau) → context vector ∈ R^64
  Bottleneck: Linear → R^16 → LayerNorm
  Decoder : Linear → R^64 → Repeat(L) → BiLSTM(32) → Dropout(0.2)
            → BiLSTM(64) → Dropout(0.2) → Linear → Sigmoid → R^f
"""

import torch
import torch.nn as nn


class TAAE(nn.Module):
    """
    Temporal Attention AutoEncoder.

    Parameters
    ----------
    input_dim : int
        Number of input features per timestep (f). Default 2 (lead_1, lead_2).
    window_len : int
        Sequence length L. Default 100.
    d_latent : int
        Bottleneck dimension. Default 16.
    d_attn : int
        Attention projection dimension. Default 32.
    dropout : float
        Dropout rate applied after every BiLSTM layer. Default 0.2.
    """

    def __init__(
        self,
        input_dim: int = 2,
        window_len: int = 100,
        d_latent: int = 16,
        d_attn: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.input_dim  = input_dim
        self.window_len = window_len
        self.d_latent   = d_latent

        # ── ENCODER ──────────────────────────────────────────────────────────
        # BiLSTM 1: hidden=64 per direction → output dim = 128
        self.enc_lstm1 = nn.LSTM(
            input_size=input_dim, hidden_size=64,
            batch_first=True, bidirectional=True
        )
        self.drop1 = nn.Dropout(dropout)

        # BiLSTM 2: hidden=32 per direction → output dim = 64
        self.enc_lstm2 = nn.LSTM(
            input_size=128, hidden_size=32,
            batch_first=True, bidirectional=True
        )
        self.drop2 = nn.Dropout(dropout)

        # ── ATTENTION ─────────────────────────────────────────────────────────
        # h2[t] ∈ R^64 → energy scalar
        self.W_a = nn.Linear(64, d_attn, bias=True)   # tanh projection
        self.v   = nn.Linear(d_attn, 1, bias=False)   # energy scoring

        # ── LATENT BOTTLENECK ─────────────────────────────────────────────────
        # context c ∈ R^64 → z ∈ R^d_latent
        self.W_z       = nn.Linear(64, d_latent, bias=True)
        self.layer_norm = nn.LayerNorm(d_latent)

        # ── DECODER ───────────────────────────────────────────────────────────
        # Project z back to R^64, then repeat across time
        self.W_proj = nn.Linear(d_latent, 64, bias=True)

        # BiLSTM 3: hidden=32 per direction → output dim = 64
        self.dec_lstm1 = nn.LSTM(
            input_size=64, hidden_size=32,
            batch_first=True, bidirectional=True
        )
        self.drop3 = nn.Dropout(dropout)

        # BiLSTM 4: hidden=64 per direction → output dim = 128
        self.dec_lstm2 = nn.LSTM(
            input_size=64, hidden_size=64,
            batch_first=True, bidirectional=True
        )
        self.drop4 = nn.Dropout(dropout)

        # Output projection: R^128 → R^f
        self.W_o = nn.Linear(128, input_dim, bias=True)

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor  shape (B, L, f)

        Returns
        -------
        x_hat  : Tensor  shape (B, L, f)   reconstructed sequence
        alpha  : Tensor  shape (B, L)      attention weights
        """
        B, L, _ = x.shape

        # ── ENCODER ──────────────────────────────────────────────────────────
        h1, _ = self.enc_lstm1(x)           # (B, L, 128)
        h1    = self.drop1(h1)

        h2, _ = self.enc_lstm2(h1)          # (B, L, 64)
        h2    = self.drop2(h2)

        # ── ATTENTION ─────────────────────────────────────────────────────────
        # energy scores:  e[t] = v^T · tanh(W_a · h2[t] + b_a)
        a = torch.tanh(self.W_a(h2))        # (B, L, d_attn)
        e = self.v(a).squeeze(-1)           # (B, L)
        alpha = torch.softmax(e, dim=-1)    # (B, L)  — attention weights

        # context vector:  c = Σ alpha[t] * h2[t]
        c = (alpha.unsqueeze(-1) * h2).sum(dim=1)   # (B, 64)

        # ── LATENT BOTTLENECK ─────────────────────────────────────────────────
        z_pre = self.W_z(c)                 # (B, d_latent)
        z     = self.layer_norm(z_pre)      # (B, d_latent)

        # ── DECODER ───────────────────────────────────────────────────────────
        z_proj = torch.relu(self.W_proj(z))         # (B, 64)
        z_proj = z_proj.unsqueeze(1).repeat(1, L, 1)  # (B, L, 64)

        h3, _ = self.dec_lstm1(z_proj)      # (B, L, 64)
        h3    = self.drop3(h3)

        h4, _ = self.dec_lstm2(h3)          # (B, L, 128)
        h4    = self.drop4(h4)

        # Output is left unconstrained because the dataset is Z-score normalized
        # (can contain negative values). A sigmoid would clamp reconstructions
        # to [0, 1] and can severely harm reconstruction quality.
        x_hat = self.W_o(h4) # (B, L, f)


        return x_hat, alpha


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = TAAE(input_dim=2, window_len=100)
    total = sum(p.numel() for p in model.parameters())
    print(f"TAAE parameters: {total:,}")

    dummy = torch.randn(8, 100, 2)
    x_hat, alpha = model(dummy)
    print(f"x_hat : {x_hat.shape}")   # expect (8, 100, 2)
    print(f"alpha : {alpha.shape}")   # expect (8, 100)
    assert alpha.shape == (8, 100)
    assert abs(alpha[0].sum().item() - 1.0) < 1e-5, "attention weights must sum to 1"
    print("Forward pass OK")
