"""2D Character-Grid Masked Diffusion Transformer (AsciiGridDiT).

Designed specifically for 2D ASCII art:
- Exact 2D axial (row, col) positional embeddings on a fixed H x W character grid.
- 2D Conv3x3 stem + 2D Depthwise ConvFFN inside every Transformer block for crisp local stroke continuity.
- DiT AdaLN-Zero conditioning on (diffusion mask ratio t + pooled CLIP text embedding).
- Cross-attention to full frozen CLIP text token sequence for fine-grained prompt details.
- Classifier-Free Guidance (CFG) + MaskGIT cosine iterative confidence decoding (~50-150ms on Mac!).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ascii_grid.vocab import MASK_TOKEN_ID, SPACE_TOKEN_ID, VOCAB_SIZE


@dataclass
class AsciiGridConfig:
    height: int = 32
    width: int = 64
    vocab_size: int = VOCAB_SIZE
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 12
    mlp_ratio: float = 4.0
    text_dim: int = 512
    dropout: float = 0.05
    text_encoder_id: str = "openai/clip-vit-base-patch32"

    def to_dict(self):
        return asdict(self)


class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0, 1], shape [B]
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float()[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, kv_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        kv_dim = kv_dim or d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(kv_dim, d_model, bias=False)
        self.v_proj = nn.Linear(kv_dim, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        kv = x if context is None else context
        M = kv.shape[1]

        q = self.q_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if context_mask is not None:
            # context_mask: [B, M] boolean (True = attend, False = ignore)
            attn_mask = context_mask[:, None, None, :].to(dtype=torch.bool)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class Conv2DFFN(nn.Module):
    """Feed-forward network with a 2D depthwise 3x3 conv for explicit neighbor stroke alignment."""

    def __init__(self, d_model: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, D = x.shape
        h = self.fc1(x)
        h_2d = h.transpose(1, 2).reshape(B, -1, H, W)
        h = h + self.dwconv(h_2d).flatten(2).transpose(1, 2)
        h = self.drop(self.act(h))
        return self.fc2(h)


class DiTGridBlock(nn.Module):
    """DiT-style block: AdaLN-Zero Self-Attention -> Cross-Attention to CLIP -> AdaLN-Zero 2D ConvFFN."""

    def __init__(self, d_model: int, n_heads: int, text_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.norm_cross = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, kv_dim=text_dim, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = Conv2DFFN(d_model, mlp_ratio=mlp_ratio, dropout=dropout)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text_seq: torch.Tensor,
        text_mask: Optional[torch.Tensor],
        H: int,
        W: int,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)

        # 1. Self-Attention on the 2D grid
        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x = x + gate_msa[:, None, :] * self.self_attn(h)

        # 2. Cross-Attention to frozen CLIP text tokens
        x = x + self.cross_attn(self.norm_cross(x), context=text_seq, context_mask=text_mask)

        # 3. 2D ConvFFN
        h = self.norm2(x) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.ffn(h, H, W)
        return x


class AsciiGridDiT(nn.Module):
    """Custom ~42M-param 2D Character-Grid Masked Diffusion Transformer."""

    def __init__(self, cfg: AsciiGridConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.row_emb = nn.Embedding(cfg.height, cfg.d_model)
        self.col_emb = nn.Embedding(cfg.width, cfg.d_model)

        # 2D residual conv stem for local stroke context
        self.conv_stem = nn.Sequential(
            nn.Conv2d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
        )

        # Conditioning projections (timestep + pooled text)
        self.time_emb = SinusoidalTimestepEmbedder(cfg.d_model)
        self.text_pool_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        # Learned null embeddings for Classifier-Free Guidance (CFG)
        self.null_text_pool = nn.Parameter(torch.zeros(1, cfg.text_dim))
        self.null_text_seq = nn.Parameter(torch.zeros(1, 1, cfg.text_dim))

        self.blocks = nn.ModuleList(
            [
                DiTGridBlock(cfg.d_model, cfg.n_heads, cfg.text_dim, cfg.mlp_ratio, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model, eps=1e-6)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(
        self,
        grid_ids: torch.Tensor,
        t: torch.Tensor,
        text_seq: torch.Tensor,
        text_pool: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            grid_ids:  [B, H, W] int64 token IDs (0 = <MASK>, 1..95 = ASCII)
            t:         [B] float32 mask ratio in [0, 1]
            text_seq:  [B, L, text_dim] frozen CLIP token hidden states
            text_pool: [B, text_dim] frozen CLIP pooled text vector
            text_mask: [B, L] bool attention mask
        Returns:
            logits:    [B, H, W, vocab_size]
        """
        B, H, W = grid_ids.shape
        device = grid_ids.device

        x = self.tok_emb(grid_ids)  # [B, H, W, D]
        rows = torch.arange(H, device=device)
        cols = torch.arange(W, device=device)
        pos_2d = self.row_emb(rows)[:, None, :] + self.col_emb(cols)[None, :, :]  # [H, W, D]
        x = x + pos_2d[None, :, :, :]

        # 2D conv stem
        x_2d = x.permute(0, 3, 1, 2).contiguous()
        x = x + self.conv_stem(x_2d).permute(0, 2, 3, 1)
        x = x.reshape(B, H * W, self.cfg.d_model)

        cond = self.time_emb(t) + self.text_pool_proj(text_pool)

        for blk in self.blocks:
            x = blk(x, cond, text_seq, text_mask, H, W)

        logits = self.head(self.final_norm(x))
        return logits.view(B, H, W, self.cfg.vocab_size)

    def compute_loss(
        self,
        target_grids: torch.Tensor,
        text_seq: torch.Tensor,
        text_pool: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        cfg_drop_prob: float = 0.10,
        ink_weight: float = 4.0,
    ) -> torch.Tensor:
        """Cosine-schedule MaskGIT loss with higher weight on non-space ASCII ink strokes."""
        B, H, W = target_grids.shape
        device = target_grids.device

        # Sample cosine mask ratio r in (0.05, 1.0]
        u = torch.rand(B, device=device)
        mask_ratio = torch.cos(u * math.pi * 0.5).clamp(min=0.05, max=1.0)

        # Create per-sample random mask
        rand_grid = torch.rand(B, H, W, device=device)
        mask = rand_grid < mask_ratio[:, None, None]
        # Ensure at least 1 masked cell per sample
        empty_mask = mask.view(B, -1).sum(dim=-1) == 0
        if empty_mask.any():
            mask[empty_mask, H // 2, W // 2] = True

        noisy_grids = torch.where(mask, torch.full_like(target_grids, MASK_TOKEN_ID), target_grids)

        # Classifier-Free Guidance dropout (10% unconditional)
        if cfg_drop_prob > 0.0 and self.training:
            drop = torch.rand(B, device=device) < cfg_drop_prob
            if drop.any():
                text_pool = torch.where(
                    drop[:, None], self.null_text_pool.expand(B, -1).to(text_pool.dtype), text_pool
                )
                text_seq = torch.where(
                    drop[:, None, None],
                    self.null_text_seq.expand(B, text_seq.shape[1], -1).to(text_seq.dtype),
                    text_seq,
                )
                if text_mask is not None:
                    text_mask = torch.where(drop[:, None], torch.ones_like(text_mask), text_mask)

        logits = self.forward(noisy_grids, mask_ratio, text_seq, text_pool, text_mask)

        # Per-cell cross-entropy over masked cells, weighting ink strokes higher than spaces
        ce = F.cross_entropy(
            logits.reshape(-1, self.cfg.vocab_size),
            target_grids.reshape(-1),
            reduction="none",
        ).view(B, H, W)

        cell_w = torch.where(target_grids != SPACE_TOKEN_ID, ink_weight, 1.0)
        masked_w = cell_w * mask.float()
        return (ce * masked_w).sum() / masked_w.sum().clamp(min=1.0)

    @torch.inference_mode()
    def sample(
        self,
        text_seq: torch.Tensor,
        text_pool: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        steps: int = 20,
        guidance_scale: float = 3.5,
        temperature: float = 0.7,
    ) -> torch.Tensor:
        """Iterative MaskGIT confidence decoding with Classifier-Free Guidance."""
        self.eval()
        B = text_pool.shape[0]
        H, W = self.cfg.height, self.cfg.width
        N = H * W
        device = text_pool.device

        grid = torch.full((B, H, W), MASK_TOKEN_ID, dtype=torch.long, device=device)
        null_pool = self.null_text_pool.expand(B, -1).to(text_pool.dtype)
        null_seq = self.null_text_seq.expand(B, text_seq.shape[1], -1).to(text_seq.dtype)
        null_mask = torch.ones_like(text_mask) if text_mask is not None else None

        for step in range(steps):
            frac = step / steps
            t_cur = torch.full((B,), math.cos(frac * math.pi * 0.5), device=device)

            logits_cond = self.forward(grid, t_cur, text_seq, text_pool, text_mask)
            if guidance_scale > 1.0:
                logits_uncond = self.forward(grid, t_cur, null_seq, null_pool, null_mask)
                logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
            else:
                logits = logits_cond

            # Never predict <MASK> token
            logits[..., MASK_TOKEN_ID] = -1e9

            # Anneal temperature toward deterministic on final steps
            cur_temp = max(0.05, temperature * (1.0 - frac))
            probs = F.softmax(logits / cur_temp, dim=-1)
            flat_probs = probs.view(B * N, self.cfg.vocab_size)
            sampled = torch.multinomial(flat_probs, num_samples=1).view(B, H, W)
            conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

            # Only fill currently masked cells
            is_masked = grid == MASK_TOKEN_ID
            sampled = torch.where(is_masked, sampled, grid)
            # Already-unmasked cells keep infinite confidence so they stay locked
            conf = torch.where(is_masked, conf, torch.full_like(conf, 1e9))

            if step == steps - 1:
                grid = sampled
                break

            # Cosine schedule: how many cells remain masked for next step
            next_ratio = math.cos(((step + 1) / steps) * math.pi * 0.5)
            n_mask_next = int(round(next_ratio * N))
            if n_mask_next <= 0:
                grid = sampled
                break

            # Add slight Gumbel noise to confidence early on for diversity
            noise = -torch.log(-torch.log(torch.rand_like(conf).clamp(min=1e-6)))
            noisy_conf = conf + (cur_temp * 0.5) * noise * is_masked.float()

            # Re-mask the n_mask_next lowest-confidence cells
            flat_conf = noisy_conf.view(B, N)
            _, low_idx = torch.topk(flat_conf, k=n_mask_next, dim=-1, largest=False)
            next_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
            next_mask.scatter_(1, low_idx, True)
            grid = torch.where(next_mask.view(B, H, W), torch.full_like(sampled, MASK_TOKEN_ID), sampled)

        return grid
