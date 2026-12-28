"""Unified SLM architectures: GPT-2 Baseline and Modern Llama-style SLM.

Both architectures share:
- Consistent forward signature: forward(idx, targets=None, kv_cache=None, start_pos=0)
- Optional exact KV-cache for O(T) incremental decoding
- Scaled dot-product attention (Flash/SDPA when available)
- Residual projection init scaled by 1 / sqrt(2 * n_layer)

LlamaSLM upgrades over GPT2Baseline:
- RoPE (Rotary Position Embeddings) instead of learned absolute position embeddings
- RMSNorm instead of LayerNorm
- SwiGLU gated MLP instead of GELU FFN
- GQA (Grouped Query Attention) for smaller KV-cache footprint
- Optional QK-Norm (RMSNorm on Q and K before attention) for training stability
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class KVCache:
    """Lightweight per-layer key/value cache for autoregressive decoding."""

    def __init__(self, n_layer: int) -> None:
        self.keys: List[Optional[torch.Tensor]] = [None] * n_layer
        self.values: List[Optional[torch.Tensor]] = [None] * n_layer

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append k, v of shape (B, n_kv_head, T_new, head_dim) and return full cache."""
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]

    @property
    def seq_len(self) -> int:
        return 0 if self.keys[0] is None else int(self.keys[0].size(2))

    def crop(self, max_len: int) -> None:
        """Keep at most the most recent max_len positions."""
        for i in range(len(self.keys)):
            if self.keys[i] is not None and self.keys[i].size(2) > max_len:
                self.keys[i] = self.keys[i][:, :, -max_len:, :]
                self.values[i] = self.values[i][:, :, -max_len:, :]

    def memory_bytes(self) -> int:
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total

    def reset(self) -> None:
        for i in range(len(self.keys)):
            self.keys[i] = None
            self.values[i] = None


# ---------------------------------------------------------------------------
# Building blocks: RMSNorm, RoPE, GQA, SwiGLU
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._norm(x.float()).type_as(x)
        return out * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables of shape (max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (B, H, T, D)."""
    seq_len = x.size(2)
    c = cos[:seq_len].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    s = sin[:seq_len].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand (B, n_kv_head, T, D) -> (B, n_kv_head * n_rep, T, D) for GQA."""
    if n_rep == 1:
        return x
    B, H, T, D = x.shape
    return x[:, :, None, :, :].expand(B, H, n_rep, T, D).reshape(B, H * n_rep, T, D)


def _scaled_dot_product_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    is_causal: bool,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal and attn_mask is None,
        )
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))
    if attn_mask is not None:
        att = att + attn_mask
    elif is_causal:
        Tq, Tk = q.size(2), k.size(2)
        mask = torch.tril(torch.ones(Tq, Tk, device=q.device, dtype=torch.bool))
        att = att.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    att = F.softmax(att, dim=-1)
    if dropout_p > 0.0:
        att = F.dropout(att, p=dropout_p)
    return att @ v


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Causal Self-Attention with RoPE, QK-Norm, and KV-Cache."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.use_qk_norm = config.qk_norm

        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, config.n_embd, bias=config.bias)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(self.layer_idx, k, v)
        else:
            k_full, v_full = k, v

        k_rep = repeat_kv(k_full, self.n_rep)
        v_rep = repeat_kv(v_full, self.n_rep)

        Tk = k_rep.size(2)
        if kv_cache is not None and T == 1:
            # Single-token decode attends to all cached past positions
            is_causal = False
            attn_mask = None
        elif kv_cache is not None and T < Tk:
            # Chunked prefill into an existing cache
            offset = Tk - T
            row_idx = torch.arange(T, device=x.device).unsqueeze(1) + offset
            col_idx = torch.arange(Tk, device=x.device).unsqueeze(0)
            attn_mask = torch.zeros((1, 1, T, Tk), dtype=q.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(col_idx > row_idx, float("-inf"))
            is_causal = False
        else:
            is_causal = True
            attn_mask = None

        drop_p = self.dropout if self.training else 0.0
        y = _scaled_dot_product_causal(q, k_rep, v_rep, drop_p, is_causal=is_causal, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.resid_dropout(self.o_proj(y))


class SwiGLU(nn.Module):
    """SwiGLU gated MLP (Shazeer, 2020; used in Llama/Qwen/Mistral)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.swiglu_hidden_dim
        self.gate_proj = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.up_proj = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.down_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class LlamaBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class LlamaSLM(nn.Module):
    """Modern decoder-only SLM (RoPE + RMSNorm + SwiGLU + GQA + optional QK-Norm)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([LlamaBlock(config, i) for i in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.tok_emb.weight = self.lm_head.weight

        cos, sin = precompute_rope_freqs(config.head_dim, config.block_size, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("o_proj.weight") or pn.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def create_kv_cache(self) -> KVCache:
        return KVCache(self.config.n_layer)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        if kv_cache is not None and start_pos == 0:
            start_pos = kv_cache.seq_len
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"Sequence position {start_pos + T} exceeds block_size {self.config.block_size}."
            )

        x = self.drop(self.tok_emb(idx))
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache=kv_cache)
        x = self.norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
            return logits, loss

        if return_all_logits:
            return self.lm_head(x), None
        return self.lm_head(x[:, [-1], :]), None


# ---------------------------------------------------------------------------
# Baseline: Cleaned-up GPT-2 (direct comparison with the Vizuara notebook)
# ---------------------------------------------------------------------------


class GPT2LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class GPT2CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, kv_cache: Optional[KVCache] = None
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        Tk = k.size(2)
        if kv_cache is not None and T == 1:
            is_causal = False
            attn_mask = None
        elif kv_cache is not None and T < Tk:
            offset = Tk - T
            row_idx = torch.arange(T, device=x.device).unsqueeze(1) + offset
            col_idx = torch.arange(Tk, device=x.device).unsqueeze(0)
            attn_mask = torch.zeros((1, 1, T, Tk), dtype=q.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(col_idx > row_idx, float("-inf"))
            is_causal = False
        else:
            is_causal = True
            attn_mask = None

        drop_p = self.dropout if self.training else 0.0
        y = _scaled_dot_product_causal(q, k, v, drop_p, is_causal=is_causal, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class GPT2MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class GPT2Block(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = GPT2LayerNorm(config.n_embd, config.bias)
        self.attn = GPT2CausalSelfAttention(config, layer_idx)
        self.ln_2 = GPT2LayerNorm(config.n_embd, config.bias)
        self.mlp = GPT2MLP(config)

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), kv_cache=kv_cache)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2Baseline(nn.Module):
    """Classic GPT-2 architecture with added KV-cache support for fair benchmarking."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([GPT2Block(config, i) for i in range(config.n_layer)]),
                ln_f=GPT2LayerNorm(config.n_embd, config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def create_kv_cache(self) -> KVCache:
        return KVCache(self.config.n_layer)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        if kv_cache is not None and start_pos == 0:
            start_pos = kv_cache.seq_len
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"Sequence position {start_pos + T} exceeds block_size {self.config.block_size}."
            )

        pos = torch.arange(start_pos, start_pos + T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x, kv_cache=kv_cache)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
            return logits, loss

        if return_all_logits:
            return self.lm_head(x), None
        return self.lm_head(x[:, [-1], :]), None


def build_model(config: ModelConfig) -> nn.Module:
    """Factory that constructs either GPT2Baseline or LlamaSLM from config."""
    config.validate()
    if config.arch == "llama":
        return LlamaSLM(config)
    return GPT2Baseline(config)
