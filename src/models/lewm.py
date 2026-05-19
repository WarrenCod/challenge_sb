"""LeWM adapted for action classification pretraining.

Architecture (Track 1 — from scratch, no external weights):
  Encoder:   ViT-Ti (patch=14, embed_dim=192) → CLS token → projector MLP+BN
  Predictor: pure causal Transformer (depth=6, heads=16) — NO action conditioning
  SIGReg:    per-timestep Epps-Pulley normality test on encoder embeddings

Training objective (no stop-gradient, no EMA):
  L = MSE(ẑ_{N:T}, z_{N:T}) + λ · SIGReg(z_{1:T})

where N = context_len (default 2): predictions are only counted where at least
N context frames were available, i.e. predictor output positions [N-1, T-2].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer


# ---------------------------------------------------------------------------
# SIGReg
# ---------------------------------------------------------------------------

class SIGReg(nn.Module):
    """
    Epps-Pulley test averaged over M random projections and T timesteps.
    Input shape: (T, B, D) — per-timestep embeddings.
    The empirical characteristic function is estimated over the B (batch) axis.
    """

    def __init__(self, num_proj: int = 1024, num_knots: int = 17) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.2, 4.0, num_knots)
        self.register_buffer("t", t)
        w = torch.exp(-t ** 2 / 2)
        self.register_buffer("weights", w / w.sum())        # (K,)
        self.register_buffer("phi", torch.exp(-t ** 2 / 2))  # target CF of N(0,1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (T, B, D) → scalar"""
        D, M = z.size(-1), self.num_proj
        # Random unit-norm projections refreshed every forward pass (Monte Carlo)
        A = torch.randn(D, M, device=z.device, dtype=z.dtype)
        A = A / A.norm(p=2, dim=0, keepdim=True)
        # (T, B, M)
        h = z @ A
        # (T, B, M, K)
        h_t = h.unsqueeze(-1) * self.t
        # Empirical CF: mean over B dim (dim=-3 of shape T,B,M,K)
        ecf_cos = h_t.cos().mean(dim=-3)  # (T, M, K)
        ecf_sin = h_t.sin().mean(dim=-3)  # (T, M, K)
        # Squared deviation from N(0,1) CF, then weighted integration over K
        err = (ecf_cos - self.phi).square() + ecf_sin.square()  # (T, M, K)
        stat = (err @ self.weights) * z.size(-2)                # (T, M), scaled by B
        return stat.mean()


# ---------------------------------------------------------------------------
# Temporal predictor (pure causal transformer, no action conditioning)
# ---------------------------------------------------------------------------

class TemporalPredictor(nn.Module):
    """
    Causal autoregressive Transformer over frame embeddings.
    Replaces the action-conditioned ARPredictor from le-wm.
    AdaLN removed; uses standard pre-norm TransformerEncoderLayer.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 16,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 16,
    ) -> None:
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # pre-LN
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T, D)"""
        B, T, D = x.shape
        x = x + self.pos_emb[:, :T, :]
        # Build additive causal mask: -inf above diagonal, 0 on/below
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype),
            diagonal=1,
        )
        out = self.transformer(x, mask=causal_mask, is_causal=True)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Full LeWM model
# ---------------------------------------------------------------------------

class LeWM(nn.Module):
    """
    LeWM encoder + temporal predictor + SIGReg.

    forward() returns a dict with keys:
        loss          — total loss (used for .backward())
        pred_loss     — MSE prediction loss
        sigreg_loss   — SIGReg regularization loss (unweighted)

    No stop-gradient. No EMA. Collapse prevented solely by SIGReg.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        # Encoder
        enc_depth: int = 12,
        enc_heads: int = 3,
        patch_size: int = 14,
        img_size: int = 224,
        drop_path_rate: float = 0.0,
        # Predictor
        pred_depth: int = 6,
        pred_heads: int = 16,
        pred_ff_dim: int = 2048,
        pred_dropout: float = 0.1,
        # SIGReg
        sigreg_lambda: float = 0.09,
        sigreg_num_proj: int = 1024,
        sigreg_num_knots: int = 17,
        # Training config
        context_len: int = 2,   # N: min frames of context before counting a prediction
    ) -> None:
        super().__init__()
        self.sigreg_lambda = sigreg_lambda
        self.context_len = context_len

        # Encoder: ViT-Ti → CLS token → 1-layer MLP + BN projector
        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=0,
            global_pool="token",
            embed_dim=embed_dim,
            depth=enc_depth,
            num_heads=enc_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
            class_token=True,
            drop_path_rate=drop_path_rate,
        )
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

        # Predictor: pure causal transformer
        self.predictor = TemporalPredictor(
            embed_dim=embed_dim,
            depth=pred_depth,
            num_heads=pred_heads,
            dim_feedforward=pred_ff_dim,
            dropout=pred_dropout,
        )

        self.sigreg = SIGReg(num_proj=sigreg_num_proj, num_knots=sigreg_num_knots)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """video: (B, T, C, H, W) → z: (B, T, embed_dim). No gradient detach."""
        B, T, C, H, W = video.shape
        cls = self.vit(video.reshape(B * T, C, H, W))  # (B*T, D)
        z = self.projector(cls)                         # (B*T, D)  — BN1d works here
        return z.view(B, T, -1)                         # (B, T, D)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        video: (B, T=4, C, H, W)

        Prediction targets (N = context_len = 2):
          Predictor input:  [z_1, z_2, z_3]  (= z[:, :-1, :])
          Output positions: [ẑ_2, ẑ_3, ẑ_4]
          Used positions:   [ẑ_3, ẑ_4]  (positions 1 and 2, skip pos 0 which had only 1 ctx frame)
          Targets:          [z_3, z_4]  (= z[:, N:, :])
        """
        N = self.context_len

        # 1. Encode all T frames (no stop-grad, no EMA)
        z = self.encode(video)               # (B, T, D)

        # 2. Predict: feed [z_1...z_{T-1}], get predictions for [z_2...z_T]
        z_pred = self.predictor(z[:, :-1, :])   # (B, T-1, D)

        # 3. Prediction loss — positions with >= N context frames
        #    predictor output[i] used {z_1..z_{i+1}} → need i+1 >= N → i >= N-1
        pred_loss = F.mse_loss(z_pred[:, N - 1:, :], z[:, N:, :])

        # 4. SIGReg over all T embeddings (T, B, D)
        sigreg_loss = self.sigreg(z.permute(1, 0, 2))

        loss = pred_loss + self.sigreg_lambda * sigreg_loss
        return {"loss": loss, "pred_loss": pred_loss, "sigreg_loss": sigreg_loss}
