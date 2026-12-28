"""Shared utilities: device/dtype detection, seeding, profiling, checkpoints, plots."""

from __future__ import annotations

import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import ModelConfig


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested != "auto":
        mapping = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        return mapping[requested]
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def make_autocast_ctx(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return exact unique parameter breakdown (no double-counting tied weights)."""
    seen = set()
    total = 0
    emb = 0
    attn = 0
    mlp = 0
    norm = 0

    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total += n
        if any(k in name for k in ("tok_emb", "wte", "wpe")):
            emb += n
        elif "attn" in name:
            attn += n
        elif "mlp" in name:
            mlp += n
        elif "norm" in name or "ln_" in name or "ln1" in name or "ln2" in name:
            norm += n

    other = total - (emb + attn + mlp + norm)
    return {
        "total": total,
        "non_embedding": total - emb,
        "embedding": emb,
        "embedding_pct": round(100.0 * emb / max(total, 1), 2),
        "attention": attn,
        "mlp": mlp,
        "norm": norm,
        "other": other,
    }


def estimate_flops_per_token(config: ModelConfig) -> int:
    """Approximate forward+backward FLOPs per token using Chinchilla 6N + attention rule."""
    # Non-embedding parameter estimate
    d = config.n_embd
    L = config.n_layer
    h = config.n_head
    kv = config.n_kv_head if config.arch == "llama" else h
    hd = config.head_dim

    if config.arch == "llama":
        attn_params = d * (h + 2 * kv + h) * hd
        mlp_params = 3 * d * config.swiglu_hidden_dim
    else:
        attn_params = 4 * d * d
        mlp_params = 8 * d * d

    n_non_emb = L * (attn_params + mlp_params) + config.vocab_size * d
    attn_flops = 12 * L * h * hd * config.block_size
    return 6 * n_non_emb + attn_flops


def estimate_kv_cache_bytes_per_token(config: ModelConfig, bytes_per_elem: int = 2) -> int:
    """Bytes required per cached token per batch item (K and V across all layers)."""
    kv_heads = config.n_kv_head if config.arch == "llama" else config.n_head
    return 2 * config.n_layer * kv_heads * config.head_dim * bytes_per_elem


def profile_model_config(config: ModelConfig) -> Dict[str, Any]:
    """Build a concise profiler dict comparing architecture efficiency."""
    from .models import build_model

    model = build_model(config)
    params = count_parameters(model)
    kv_b_per_tok = estimate_kv_cache_bytes_per_token(config, bytes_per_elem=2)
    kv_full_mb = (kv_b_per_tok * config.block_size) / (1024 * 1024)
    return {
        "arch": config.arch,
        "vocab_size": config.vocab_size,
        "block_size": config.block_size,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_kv_head": config.n_kv_head if config.arch == "llama" else config.n_head,
        "n_embd": config.n_embd,
        "total_params": params["total"],
        "non_embedding_params": params["non_embedding"],
        "embedding_pct": params["embedding_pct"],
        "fp32_size_mb": round(params["total"] * 4 / (1024 * 1024), 2),
        "int8_est_mb": round(params["total"] * 1 / (1024 * 1024), 2),
        "flops_per_token": estimate_flops_per_token(config),
        "kv_bytes_per_tok_fp16": kv_b_per_tok,
        "kv_cache_mb_bs1_fp16": round(kv_full_mb, 3),
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_config: ModelConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    best_val_loss: float = float("inf"),
    history: Optional[List[Dict[str, Any]]] = None,
    tokenizer_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config.to_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "history": history or [],
        "tokenizer_path": tokenizer_path,
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> Tuple[nn.Module, ModelConfig, Dict[str, Any]]:
    from .models import build_model

    payload = torch.load(path, map_location=device, weights_only=True)
    model_cfg = ModelConfig.from_dict(payload["model_config"])
    model = build_model(model_cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return model, model_cfg, payload


def save_training_plot(
    metrics_jsonl: str | Path, out_png: str | Path, title: str = "Training Curves"
) -> None:
    """Plot train/val loss, perplexity, and LR curve from a JSONL log."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-storyforge")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eval_steps, tr_loss, va_loss, lrs = [], [], [], []
    with open(metrics_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("type") == "eval":
                eval_steps.append(row["step"])
                tr_loss.append(row["train_loss"])
                va_loss.append(row["val_loss"])
                lrs.append(row["lr"])

    if not eval_steps:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(eval_steps, tr_loss, label="Train Loss", color="#2563eb", linewidth=2)
    axes[0].plot(eval_steps, va_loss, label="Val Loss", color="#dc2626", linewidth=2)
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    va_ppl = [float(np.exp(min(v, 20.0))) for v in va_loss]
    axes[1].plot(eval_steps, va_ppl, label="Val Perplexity", color="#7c3aed", linewidth=2)
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_title("Validation Perplexity")
    axes[1].grid(alpha=0.3)

    axes[2].plot(eval_steps, lrs, label="Learning Rate", color="#059669", linewidth=2)
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("LR")
    axes[2].set_title("Cosine LR Schedule")
    axes[2].grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
