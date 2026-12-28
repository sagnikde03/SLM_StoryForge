"""Typed configuration dataclasses for StoryForge-SLM."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ModelConfig:
    arch: str = "llama"  # "gpt2" or "llama"
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 6
    n_kv_head: int = 2  # Used by LlamaSLM for GQA; equals n_head for MHA
    n_embd: int = 384
    multiple_of: int = 64  # Rounds SwiGLU hidden dim for hardware efficiency
    ffn_hidden_dim: Optional[int] = None  # Explicit override if set
    dropout: float = 0.05
    bias: bool = False
    qk_norm: bool = True  # Optional Q/K RMSNorm (Gemma-2 / Qwen-3 / OLMo-2 style)
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def validate(self) -> None:
        if self.arch not in ("gpt2", "llama"):
            raise ValueError(f"Unsupported arch={self.arch!r}; expected 'gpt2' or 'llama'.")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head}).")
        if self.arch == "llama":
            if self.n_head % self.n_kv_head != 0:
                raise ValueError(
                    f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})."
                )
            head_dim = self.n_embd // self.n_head
            if head_dim % 2 != 0:
                raise ValueError(f"RoPE requires even head_dim, got {head_dim}.")
        if self.vocab_size < 16:
            raise ValueError(f"vocab_size too small: {self.vocab_size}")
        if self.block_size < 8:
            raise ValueError(f"block_size too small: {self.block_size}")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def swiglu_hidden_dim(self) -> int:
        if self.ffn_hidden_dim is not None:
            return self.ffn_hidden_dim
        # Standard Llama 8/3 * d_model rounded up to multiple_of
        hidden = int(2 * (4 * self.n_embd) / 3)
        return self.multiple_of * ((hidden + self.multiple_of - 1) // self.multiple_of)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum_steps: int = 8
    max_steps: int = 2500
    eval_interval: int = 250
    eval_steps: int = 50
    log_interval: int = 25
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 150
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    dtype: str = "auto"  # "auto" | "bfloat16" | "float16" | "float32"
    compile_model: bool = False
    save_best: bool = True
    save_last: bool = True

    def validate(self) -> None:
        if self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be <= learning_rate ({self.learning_rate})! "
                "(Note: the original Vizuara notebook had a bug where min_lr=5e-4 > lr=1e-4.)"
            )
        if self.warmup_steps >= self.max_steps:
            # Allow tiny runs but warn cleanly via clamping in schedule
            pass
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj", "c_fc"]
    )

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LoRAConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


def load_experiment_config(path: str | Path) -> Tuple[str, ModelConfig, TrainConfig]:
    """Load an experiment JSON config file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    name = raw.get("name", Path(path).stem)
    model_cfg = ModelConfig.from_dict(raw.get("model", {}))
    train_cfg = TrainConfig.from_dict(raw.get("train", {}))
    return name, model_cfg, train_cfg
