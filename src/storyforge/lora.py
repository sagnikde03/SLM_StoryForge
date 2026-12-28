"""Low-Rank Adaptation (LoRA) implemented from scratch in pure PyTorch.

Features:
- Drop-in LoRALinear wrapper around any nn.Linear target module
- Zero-initialized B matrix so adapted model starts identical to pretrained base
- Trainable parameter summary (exact count and percentage)
- Exact weight merging & unmerging for zero-overhead inference deployment
- Adapter-only checkpoint save/load (KB-sized diffs instead of full model weights)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoRAConfig


class LoRALinear(nn.Module):
    """Linear layer augmented with a trainable low-rank bypass: W + (alpha/r) * B @ A."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}.")
        self.base = base_layer
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((rank, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        delta = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.sub_(delta)
        self.merged = False


def inject_lora(model: nn.Module, lora_cfg: LoRAConfig) -> List[str]:
    """Freeze base model weights and wrap matching nn.Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(lora_cfg.target_modules)
    replaced: List[str] = []

    def _walk(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and name in target_set:
                setattr(
                    parent,
                    name,
                    LoRALinear(
                        child,
                        rank=lora_cfg.rank,
                        alpha=lora_cfg.alpha,
                        dropout=lora_cfg.dropout,
                    ),
                )
                replaced.append(full_name)
            elif not isinstance(child, LoRALinear):
                _walk(child, full_name)

    _walk(model, "")
    if not replaced:
        raise ValueError(
            f"No linear layers matched target_modules={sorted(target_set)}."
        )
    return replaced


def lora_trainable_summary(model: nn.Module) -> Dict[str, float]:
    """Return total, trainable, and trainable% parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_pct": 100.0 * trainable / max(total, 1),
    }


def merge_lora_inplace(model: nn.Module) -> nn.Module:
    """Merge all LoRALinear adapters into their base nn.Linear weights and unwrap."""
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                setattr(parent, child_name, child.base)
    return model


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only trainable LoRA A/B tensors for tiny adapter checkpoints."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".lora_A" in k or ".lora_B" in k
    }


def save_lora_adapter(
    model: nn.Module, lora_cfg: LoRAConfig, path: str | Path, extra_meta: Optional[Dict] = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lora_config": lora_cfg.to_dict(),
        "lora_state_dict": extract_lora_state_dict(model),
        "meta": extra_meta or {},
    }
    torch.save(payload, path)


def load_lora_adapter(model: nn.Module, path: str | Path) -> Tuple[LoRAConfig, Dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    lora_cfg = LoRAConfig.from_dict(payload["lora_config"])
    inject_lora(model, lora_cfg)
    missing, unexpected = model.load_state_dict(payload["lora_state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys: {unexpected}")
    return lora_cfg, payload.get("meta", {})
