import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    """Centered moving average for trend-seasonal decomposition."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        return self.avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)


class SlopeHuberLoss(nn.Module):
    """Huber loss + first-difference (dT/dt) slope loss to preserve diurnal peaks."""

    def __init__(self, beta: float = 0.02, slope_weight: float = 0.5):
        super().__init__()
        self.huber = nn.SmoothL1Loss(beta=beta)
        self.slope_weight = slope_weight

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        point_loss = self.huber(pred, true)
        if pred.shape[1] > 1 and self.slope_weight > 0:
            pred_diff = pred[:, 1:, :] - pred[:, :-1, :]
            true_diff = true[:, 1:, :] - true[:, :-1, :]
            slope_loss = F.l1_loss(pred_diff, true_diff)
            return point_loss + self.slope_weight * slope_loss
        return point_loss


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for patch-level self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len = q.shape[2]
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(q.dtype)
        return self._apply_rope(q, cos, sin), self._apply_rope(k, cos, sin)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return (x * cos) + (self._rotate_half(x) * sin)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ModernAttention(nn.Module):
    """Multi-head self-attention using PyTorch SDPA + RoPE."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15, max_seq_len: int = 512):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv_proj(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = self.rope(q, k)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(attn_out)


class ModernEncoderLayer(nn.Module):
    """Pre-LN Transformer block with RMSNorm, SDPA+RoPE, and SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.15, max_seq_len: int = 512):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = ModernAttention(d_model, n_heads, dropout=dropout, max_seq_len=max_seq_len)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_drop(self.attn(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class PatchEmbedding(nn.Module):
    """Channel-independent subseries patching with optional temporal feature projection."""

    def __init__(self, seq_len: int, patch_len: int, stride: int, d_model: int,
                 time_dim: int = 4, dropout: float = 0.15):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.pad_len = stride if (seq_len - patch_len) % stride != 0 else 0
        padded_len = seq_len + self.pad_len
        self.num_patches = (padded_len - patch_len) // stride + 1

        self.value_proj = nn.Linear(patch_len, d_model)
        self.time_proj = nn.Linear(time_dim * patch_len, d_model) if time_dim > 0 else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor = None):
        B, L, C = x.shape
        x_ch = x.permute(0, 2, 1)
        if self.pad_len > 0:
            x_ch = F.pad(x_ch, (0, self.pad_len), mode='replicate')
        patches = x_ch.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        tokens = self.value_proj(patches)

        if self.time_proj is not None and x_mark is not None:
            xm = x_mark.permute(0, 2, 1)
            if self.pad_len > 0:
                xm = F.pad(xm, (0, self.pad_len), mode='replicate')
            xm_patches = xm.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            xm_patches = xm_patches.permute(0, 2, 1, 3).contiguous().view(B, self.num_patches, -1)
            time_tokens = self.time_proj(xm_patches).unsqueeze(1)
            tokens = tokens + time_tokens

        tokens = tokens.reshape(B * C, self.num_patches, -1)
        return self.dropout(tokens), C


class CrossVariateBlock(nn.Module):
    """Cross-variable self-attention at each patch (iTransformer-style channel fusion)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, B: int, n_vars: int) -> torch.Tensor:
        # x: (B * C, N_p, D) -> (B * N_p, C, D)
        _, N_p, D = x.shape
        xv = self.norm(x).view(B, n_vars, N_p, D).permute(0, 2, 1, 3).reshape(B * N_p, n_vars, D)
        qkv = self.qkv_proj(xv).view(B * N_p, n_vars, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B * N_p, n_vars, D)
        out = self.out_proj(attn_out).view(B, N_p, n_vars, D).permute(0, 2, 1, 3).reshape(B * n_vars, N_p, D)
        return x + self.drop(out)


class TempformerV2(nn.Module):
    """
    TempformerV2.1 Multivariate Architecture:
      - Last-value anchoring (NLinear-style) + per-window std scaling
      - Moving-average Trend + Seasonal decomposition (linear trend extrapolator + patch Transformer)
      - Channel-independent patching + Pre-LN RMSNorm / RoPE / SwiGLU / SDPA encoder
      - Cross-variate attention across physical drivers (ATMP, WSPD -> WTMP) when enc_in > 1
      - Regularized bottleneck head + future time-feature conditioning (x_mark_dec)
    """

    def __init__(
        self,
        enc_in: int,
        c_out: int,
        seq_len: int,
        out_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.15,
        head_dropout: float = 0.25,
        patch_len: int = 16,
        stride: int = 8,
        freq: str = 'h',
        embed: str = 'timeF',
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = out_len
        self.enc_in = enc_in
        self.c_out = c_out

        freq_map = {'h': 4, 't': 5, 's': 6, 'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        time_dim = freq_map.get(freq, 4) if embed == 'timeF' else 0

        # Decomposition & trend branch
        self.decomp = MovingAvg(kernel_size=25)
        self.trend_head = nn.Linear(seq_len, out_len)

        # Seasonal branch (Patch + Modern Transformer)
        self.patch_embed = PatchEmbedding(
            seq_len=seq_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            time_dim=time_dim,
            dropout=dropout,
        )
        num_patches = self.patch_embed.num_patches

        self.encoder_layers = nn.ModuleList([
            ModernEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                max_seq_len=max(num_patches, 64),
            )
            for _ in range(e_layers)
        ])
        self.cross_variate = CrossVariateBlock(d_model, n_heads, dropout=dropout) if enc_in > 1 else None
        self.final_norm = RMSNorm(d_model)

        # Bottleneck head to prevent overfitting on longer lookbacks (e.g. sl336)
        bottleneck_dim = 32
        self.head_proj = nn.Linear(d_model, bottleneck_dim)
        self.head_drop = nn.Dropout(head_dropout)
        self.head_out = nn.Linear(num_patches * bottleneck_dim, out_len)

        # Future timestamp conditioning (diurnal/seasonal phase)
        self.future_time_head = (
            nn.Sequential(
                nn.Linear(time_dim, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            if time_dim > 0
            else None
        )

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        B = x_enc.shape[0]

        # 1. Last-value anchoring + per-window std scaling
        x_last = x_enc[:, -1:, :].detach()
        x_centered = x_enc - x_last
        stdev = torch.sqrt(
            torch.var(x_centered, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        x_norm = x_centered / stdev  # (B, L, C), anchored at 0 at t=-1

        # 2. Trend + Seasonal decomposition
        trend = self.decomp(x_norm)
        seasonal = x_norm - trend

        # Trend extrapolation (channel-independent)
        trend_out = self.trend_head(trend.permute(0, 2, 1)).permute(0, 2, 1)  # (B, pred_len, C)

        # 3. Seasonal Patch + Modern Transformer Encoder
        tokens, n_vars = self.patch_embed(seasonal, x_mark_enc)  # (B * C, N_p, d_model)
        for layer in self.encoder_layers:
            tokens = layer(tokens)
        if self.cross_variate is not None and n_vars > 1:
            tokens = self.cross_variate(tokens, B, n_vars)
        tokens = self.final_norm(tokens)

        # 4. Regularized bottleneck projection
        tokens = self.head_drop(F.gelu(self.head_proj(tokens)))  # (B * C, N_p, 32)
        tokens = tokens.reshape(B, n_vars, -1)
        seasonal_out = self.head_out(tokens).permute(0, 2, 1)  # (B, pred_len, C)

        out = trend_out + seasonal_out

        # Slice target channels if features == 'MS' (c_out < C)
        if out.shape[-1] != self.c_out:
            out = out[:, :, -self.c_out:]
            stdev_out = stdev[:, :, -self.c_out:]
            last_out = x_last[:, :, -self.c_out:]
        else:
            stdev_out = stdev
            last_out = x_last

        # 5. Future time-feature conditioning
        if self.future_time_head is not None and x_mark_dec is not None:
            future_mark = x_mark_dec[:, -self.pred_len:, :]  # (B, pred_len, T)
            out = out + self.future_time_head(future_mark)

        # 6. Restore scale and last-value anchor
        out = out * stdev_out + last_out
        return out
