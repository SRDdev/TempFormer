import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., ICLR 2022)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        self.mean = None
        self.stdev = None

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise ValueError(f"Unsupported RevIN mode: {mode}")
        return x

    def _get_statistics(self, x: torch.Tensor):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev + self.mean
        return x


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

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ModernAttention(nn.Module):
    """Multi-head self-attention using PyTorch SDPA + RoPE."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_seq_len: int = 512):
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
        q, k, v = qkv.unbind(dim=2)  # each: (B, L, H, head_dim)
        q = q.transpose(1, 2)  # (B, H, L, head_dim)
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

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, max_seq_len: int = 512):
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
                 time_dim: int = 4, dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # Replication padding at the end so every timestep is covered
        self.pad_len = stride if (seq_len - patch_len) % stride != 0 else 0
        padded_len = seq_len + self.pad_len
        self.num_patches = (padded_len - patch_len) // stride + 1

        self.value_proj = nn.Linear(patch_len, d_model)
        self.time_proj = nn.Linear(time_dim * patch_len, d_model) if time_dim > 0 else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor = None):
        """
        Args:
            x: (B, L, C)
            x_mark: (B, L, T) or None
        Returns:
            tokens: (B * C, num_patches, d_model)
            n_vars: C
        """
        B, L, C = x.shape
        # (B, C, L)
        x_ch = x.permute(0, 2, 1)
        if self.pad_len > 0:
            x_ch = F.pad(x_ch, (0, self.pad_len), mode='replicate')
        # (B, C, num_patches, patch_len)
        patches = x_ch.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        tokens = self.value_proj(patches)  # (B, C, num_patches, d_model)

        if self.time_proj is not None and x_mark is not None:
            # x_mark: (B, L, T) -> (B, T, L)
            xm = x_mark.permute(0, 2, 1)
            if self.pad_len > 0:
                xm = F.pad(xm, (0, self.pad_len), mode='replicate')
            # (B, T, num_patches, patch_len) -> (B, num_patches, T * patch_len)
            xm_patches = xm.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            xm_patches = xm_patches.permute(0, 2, 1, 3).contiguous().view(B, self.num_patches, -1)
            time_tokens = self.time_proj(xm_patches).unsqueeze(1)  # (B, 1, num_patches, d_model)
            tokens = tokens + time_tokens

        tokens = tokens.reshape(B * C, self.num_patches, -1)
        return self.dropout(tokens), C


class TempformerV2(nn.Module):
    """
    Modernized TempFormer architecture:
      - RevIN (reversible instance normalization) for distribution-shift robustness
      - Channel-independent patching (PatchTST-style) + temporal feature embedding
      - Pre-LN Transformer encoder with RMSNorm, RoPE, SwiGLU, and PyTorch SDPA
      - Direct flatten + linear prediction head (no autoregressive/zero-padded decoder)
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
        dropout: float = 0.1,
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

        self.revin = RevIN(enc_in, affine=True)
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
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(num_patches * d_model, out_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        """
        Compatible with existing TempFormer forward signature (ignores decoder inputs).
        """
        B = x_enc.shape[0]
        # 1. Instance normalization
        x = self.revin(x_enc, 'norm')  # (B, L, C)

        # 2. Patching (channel-independent)
        tokens, n_vars = self.patch_embed(x, x_mark_enc)  # (B * C, N_p, d_model)

        # 3. Pre-LN + RoPE + SDPA + SwiGLU encoder
        for layer in self.encoder_layers:
            tokens = layer(tokens)
        tokens = self.final_norm(tokens)

        # 4. Direct flatten + linear projection
        tokens = tokens.reshape(B, n_vars, -1)  # (B, C, N_p * d_model)
        out = self.head(tokens)  # (B, C, pred_len)
        out = out.permute(0, 2, 1)  # (B, pred_len, C)

        # 5. Instance denormalization
        out = self.revin(out, 'denorm')

        # If features == 'MS' and c_out == 1, return target channel
        if out.shape[-1] != self.c_out:
            out = out[:, :, -self.c_out:]
        return out
