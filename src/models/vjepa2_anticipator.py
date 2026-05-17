"""V-JEPA 2 encoder + motion + future-anticipator + class-conditional probe.

Pipeline::

  backbone(4 frames)  ->  (B, 512, d)
      t0 = tokens[:, :256]    frames 1,2  (tubelet position 0)
      t1 = tokens[:, 256:]    frames 3,4  (tubelet position 1)

  motion = MotionEncoder((t1 - t0).detach())            (B, 256, d)
  future = Anticipator(q=K=32, kv=[t0.det, t1.det, motion])  (B, 32, d)

  probe queries = cat(class_queries[33], global_queries[16])  (49, d)
  probe context = cat(t0, t1, motion, future)                 (B, 800, d)
  probe -> (B, 49, d)

  class_logits = cos(probe_out[:33], prototypes[33]) / temperature
  global_logits = Linear(d, 33)(mean(probe_out[33:]))
  logits = class_logits + global_logits

Detach contract — to avoid the asymmetric backbone gradient pushes that have
caused collapse in past runs (vjepa2_forecast post-mortems), every cold-init
module receives detached backbone tensors. Backbone gradient reaches the
encoder only through the probe's t0 / t1 keys (undetached), which is the same
single fine-tuning path used by vjepa2_probe and vjepa2_forecast.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vjepa2 import VJepa2EncoderWrap
from models.vjepa2_probe import _CrossAttn, _MLP, _SelfAttn


class MotionEncoder(nn.Module):
    """LN -> MLP(d -> mlp_ratio*d -> d) + residual -> LN.

    Input must be detached by the caller (we use ``(t1 - t0).detach()``).
    """

    def __init__(self, dim: int, mlp_ratio: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        h = self.norm_in(delta)
        h = self.fc2(self.drop1(self.act(self.fc1(h))))
        return self.norm_out(delta + self.drop2(h))


class Anticipator(nn.Module):
    """K learnable future-query tokens cross-attend over [t0, t1, motion].

    One cross-attn block + one self-attn block + MLP, all pre-LN + residual.
    Returns ``(B, K, d)`` — future-state tokens to concatenate to the probe context.
    """

    def __init__(
        self,
        dim: int,
        n_tokens: int = 32,
        n_heads: int = 16,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.empty(n_tokens, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.norm_q_cross = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = _CrossAttn(dim, n_heads)

        self.norm_q_self = nn.LayerNorm(dim)
        self.self_attn = _SelfAttn(dim, n_heads)

        self.norm_q_mlp = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio)

        self.norm_out = nn.LayerNorm(dim)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        # context: (B, N_ctx, d) — caller passes [t0.det, t1.det, motion]
        B = context.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, K, d)
        q = q + self.cross_attn(self.norm_q_cross(q), self.norm_kv(context))
        q = q + self.self_attn(self.norm_q_self(q))
        q = q + self.mlp(self.norm_q_mlp(q))
        return self.norm_out(q)


class _ProbeBlockExternal(nn.Module):
    """Same shape as ``vjepa2_probe._ProbeBlock`` but operates on caller-supplied queries."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm_q1 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = _CrossAttn(dim, num_heads)
        self.norm_q2 = nn.LayerNorm(dim)
        self.self_attn = _SelfAttn(dim, num_heads)
        self.norm_q3 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.cross_attn(self.norm_q1(q), self.norm_kv(kv))
        q = q + self.self_attn(self.norm_q2(q))
        q = q + self.mlp(self.norm_q3(q))
        return q


class AttnProbeExternal(nn.Module):
    """Attentive probe that consumes externally-provided queries (no internal nn.Parameter).

    Returns the per-query output tokens ``(B, Q, d)`` after the final norm — the
    caller routes individual query outputs to its dual heads.
    """

    def __init__(
        self,
        dim: int,
        n_blocks: int = 2,
        n_heads: int = 16,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_ProbeBlockExternal(dim, n_heads, mlp_ratio) for _ in range(n_blocks)]
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, queries: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # queries: (B, Q, d), kv: (B, N, d) -> (B, Q, d)
        q = queries
        for blk in self.blocks:
            q = blk(q, kv)
        return self.norm_out(q)


class VJepa2AnticipatorClassifier(nn.Module):
    """V-JEPA 2 + MotionEncoder + Anticipator + class-conditional probe + dual head."""

    def __init__(
        self,
        num_classes: int,
        hf_id: str = "facebook/vjepa2-vitl-fpc64-256",
        pretrained: bool = True,
        num_frames: int = 4,
        image_size: int = 256,
        patch_size: int = 16,
        drop_path: float = 0.3,
        head_dropout: float = 0.1,
        probe_n_blocks: int = 2,
        probe_n_heads: int = 16,
        probe_mlp_ratio: int = 4,
        n_global_queries: int = 16,
        n_future_tokens: int = 32,
    ) -> None:
        super().__init__()
        self.spatial = VJepa2EncoderWrap(
            hf_id=hf_id,
            pretrained=pretrained,
            num_frames=num_frames,
            image_size=image_size,
            drop_path=drop_path,
        )
        d = self.spatial.embed_dim
        self._n_spatial = (image_size // patch_size) ** 2  # 256 for default config
        self._num_classes = num_classes
        self._num_frames = num_frames
        self._n_class_queries = num_classes
        self._n_global_queries = n_global_queries

        self.motion = MotionEncoder(dim=d, mlp_ratio=4, dropout=0.1)
        self.anticipator = Anticipator(
            dim=d,
            n_tokens=n_future_tokens,
            n_heads=probe_n_heads,
            mlp_ratio=probe_mlp_ratio,
        )

        # Names contain "queries" so utils.build_llrd_param_groups exempts them
        # from weight decay (they're 2-D but logically embeddings, not Linears).
        self.class_queries = nn.Parameter(torch.empty(num_classes, d))
        self.global_queries = nn.Parameter(torch.empty(n_global_queries, d))
        nn.init.trunc_normal_(self.class_queries, std=0.02)
        nn.init.trunc_normal_(self.global_queries, std=0.02)

        self.probe = AttnProbeExternal(
            dim=d,
            n_blocks=probe_n_blocks,
            n_heads=probe_n_heads,
            mlp_ratio=probe_mlp_ratio,
        )

        self.class_prototypes = nn.Parameter(torch.empty(num_classes, d))
        nn.init.trunc_normal_(self.class_prototypes, std=0.02)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.07)))

        self.head_drop = nn.Dropout(head_dropout)
        self.global_head = nn.Linear(d, num_classes)
        nn.init.trunc_normal_(self.global_head.weight, std=0.02)
        nn.init.zeros_(self.global_head.bias)

    def _forward_visible(self, visible: torch.Tensor):
        """Encode visible frames and run the full classification head.

        Returns ``(logits, future)``: ``future`` is the (B, K=32, d) anticipator
        output, exposed so the aux supervision branch can pool and compare it
        to the V-JEPA features of the actual future frames.
        """
        tokens = self.spatial(visible)                          # (B, 512, d)
        N_s = self._n_spatial
        t0 = tokens[:, :N_s]                                    # (B, 256, d) frames 1,2
        t1 = tokens[:, N_s : 2 * N_s]                           # (B, 256, d) frames 3,4

        # Cold-init modules receive only detached backbone signal — their gradients
        # never reach the encoder (only the probe's t0/t1 keys do).
        delta = (t1 - t0).detach()                              # (B, 256, d)
        motion = self.motion(delta)                             # (B, 256, d)
        anticip_ctx = torch.cat(
            [t0.detach(), t1.detach(), motion], dim=1
        )                                                       # (B, 768, d)
        future = self.anticipator(anticip_ctx)                  # (B, 32, d)

        B = visible.shape[0]
        queries = torch.cat([self.class_queries, self.global_queries], dim=0)
        queries = queries.unsqueeze(0).expand(B, -1, -1)        # (B, 49, d)
        probe_ctx = torch.cat([t0, t1, motion, future], dim=1)  # (B, 800, d)
        probe_out = self.probe(queries, probe_ctx)              # (B, 49, d)

        n_cls = self._n_class_queries
        class_out = self.head_drop(probe_out[:, :n_cls])        # (B, 33, d)
        global_out = self.head_drop(probe_out[:, n_cls:].mean(dim=1))  # (B, d)

        class_feats = F.normalize(class_out, dim=-1)
        proto = F.normalize(self.class_prototypes, dim=-1)
        # Each class query is matched against its OWN prototype (diagonal cosine sim).
        # Per-class logit = <class_feat[i], proto[i]> / temperature.
        cos_diag = (class_feats * proto.unsqueeze(0)).sum(dim=-1)  # (B, 33)
        temperature = self.log_temperature.exp().clamp(min=0.01)
        class_logits = cos_diag / temperature

        global_logits = self.global_head(global_out)            # (B, 33)
        return class_logits + global_logits, future

    def forward(self, video: torch.Tensor):
        """Standard path: (B, T=4, C, H, W) -> logits (B, 33).

        Aux-supervision path: (B, T=4+K, C, H, W) -> (logits, aux_loss).
            - visible = video[:, :4]   (frames 1..4, the only frames available at test time)
            - aux     = video[:, 4:]   (future frames, training-only target)
            Aux features are encoded under torch.no_grad() — no backward through them.
            Loss = 1 - cosine(mean-pool(anticipator out), mean-pool(future V-JEPA tokens)).
        Aux is computed only when self.training is True; in eval, even if extra frames
        slip through, we ignore them and return logits only.
        """
        T = video.shape[1]
        n = self._num_frames
        aux_active = self.training and T > n

        visible = video[:, :n]
        logits, future = self._forward_visible(visible)
        if not aux_active:
            return logits

        with torch.no_grad():
            future_video = video[:, n:].contiguous()
            target_tokens = self.spatial(future_video)          # (B, 512, d)
            target_pooled = target_tokens.mean(dim=1)           # (B, d)
            target_pooled = F.normalize(target_pooled.float(), dim=-1)

        future_pooled = F.normalize(future.mean(dim=1).float(), dim=-1)  # (B, d)
        aux_loss = 1.0 - (future_pooled * target_pooled).sum(dim=-1).mean()
        return logits, aux_loss

    def ordered_layers(self):
        """Shallowest -> deepest, for build_llrd_param_groups."""
        return self.spatial.ordered_layers()
