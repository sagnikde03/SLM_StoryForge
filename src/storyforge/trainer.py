"""Clean, bug-free pretraining and SFT trainer for StoryForge-SLM.

Fixes every issue found in the original Vizuara notebook:
1. LR schedule properly warms up to `learning_rate` and cosine-decays DOWN to `min_lr`.
2. Scheduler steps once per OPTIMIZER step, strictly AFTER `optimizer.step()`.
3. Decoupled AdamW weight decay: applied only to 2D+ weight matrices, NOT biases/norms.
4. Saves full resumable checkpoints + JSONL telemetry + Matplotlib curves.
5. Tracks real throughput (tokens/sec), grad norm, validation perplexity, and best checkpoint.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import ModelConfig, TrainConfig
from .utils import (
    make_autocast_ctx,
    resolve_device,
    resolve_dtype,
    save_checkpoint,
    save_training_plot,
    seed_everything,
)


def get_cosine_lr(
    step: int,
    max_steps: int,
    learning_rate: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay from learning_rate down to min_lr."""
    if step < warmup_steps:
        return learning_rate * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    decay_steps = max(max_steps - warmup_steps, 1)
    progress = (step - warmup_steps) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)


def configure_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    use_fused: bool = False,
) -> torch.optim.AdamW:
    """Apply weight decay only to trainable 2D+ weight tensors (exclude biases & norms)."""
    decay_params = []
    nodecay_params = []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    extra: Dict[str, Any] = {}
    if use_fused:
        extra["fused"] = True
    return torch.optim.AdamW(
        param_groups, lr=learning_rate, betas=(beta1, beta2), eps=eps, **extra
    )


@torch.inference_mode()
def estimate_loss(
    model: nn.Module,
    train_sample_fn: Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]],
    val_sample_fn: Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int,
    eval_steps: int,
    device: torch.device,
    autocast_ctx,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for name, fn in (("train", train_sample_fn), ("val", val_sample_fn)):
        losses = []
        for _ in range(eval_steps):
            x, y = fn(batch_size, device)
            with autocast_ctx:
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        out[name] = sum(losses) / max(len(losses), 1)
    model.train()
    return out


def run_training(
    model: nn.Module,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    train_sample_fn: Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]],
    val_sample_fn: Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]],
    out_dir: str | Path,
    tokenizer_path: Optional[str] = None,
    resume_from: Optional[str | Path] = None,
    title: str = "StoryForge-SLM Training",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run Stage-1 pretraining or Stage-2 SFT with full telemetry and checkpointing."""
    train_cfg.validate()
    seed_everything(train_cfg.seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    device = resolve_device(train_cfg.device)
    dtype = resolve_dtype(train_cfg.dtype, device)
    model.to(device)

    use_fused = device.type == "cuda"
    try:
        optimizer = configure_optimizer(
            model,
            learning_rate=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            beta1=train_cfg.beta1,
            beta2=train_cfg.beta2,
            use_fused=use_fused,
        )
    except TypeError:
        optimizer = configure_optimizer(
            model,
            learning_rate=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            beta1=train_cfg.beta1,
            beta2=train_cfg.beta2,
            use_fused=False,
        )

    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        if verbose:
            print(f"[resume] Resumed from {resume_from} at step {start_step} (best_val={best_val_loss:.4f})")

    if train_cfg.compile_model and hasattr(torch, "compile") and device.type == "cuda":
        model = torch.compile(model)  # type: ignore

    # Save run config snapshot
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "title": title,
                "model": model_cfg.to_dict(),
                "train": train_cfg.to_dict(),
                "device": str(device),
                "dtype": str(dtype),
                "tokenizer_path": tokenizer_path,
            },
            f,
            indent=2,
        )

    tokens_per_step = train_cfg.batch_size * model_cfg.block_size * train_cfg.grad_accum_steps
    if verbose:
        print(
            f"[train] {title} | arch={model_cfg.arch} | device={device} | dtype={dtype} | "
            f"tokens/step={tokens_per_step:,} | max_steps={train_cfg.max_steps}"
        )

    t0_all = time.perf_counter()
    t_interval = time.perf_counter()
    tokens_since_log = 0

    mode = "a" if resume_from is not None else "w"
    with open(metrics_path, mode, encoding="utf-8") as log_f:
        model.train()
        for step in range(start_step, train_cfg.max_steps):
            lr = get_cosine_lr(
                step=step,
                max_steps=train_cfg.max_steps,
                learning_rate=train_cfg.learning_rate,
                min_lr=train_cfg.min_lr,
                warmup_steps=train_cfg.warmup_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Evaluate periodically (including step 0 and final step)
            should_eval = (
                step == start_step
                or (step + 1) % train_cfg.eval_interval == 0
                or step + 1 == train_cfg.max_steps
            )
            if should_eval and step == start_step:
                eval_ctx = make_autocast_ctx(device, dtype)
                losses = estimate_loss(
                    model,
                    train_sample_fn,
                    val_sample_fn,
                    train_cfg.batch_size,
                    train_cfg.eval_steps,
                    device,
                    eval_ctx,
                )
                row = {
                    "type": "eval",
                    "step": step,
                    "train_loss": round(losses["train"], 5),
                    "val_loss": round(losses["val"], 5),
                    "val_ppl": round(math.exp(min(losses["val"], 20.0)), 3),
                    "lr": lr,
                    "elapsed_s": round(time.perf_counter() - t0_all, 3),
                }
                history.append(row)
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if verbose:
                    print(
                        f"  step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                        f"ppl {row['val_ppl']:7.2f} | lr {lr:.2e}"
                    )

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(train_cfg.grad_accum_steps):
                x, y = train_sample_fn(train_cfg.batch_size, device)
                with make_autocast_ctx(device, dtype):
                    _, loss = model(x, y)
                    scaled = loss / train_cfg.grad_accum_steps
                accum_loss += float(loss.item()) / train_cfg.grad_accum_steps
                scaler.scale(scaled).backward()
                tokens_since_log += int(x.numel())

            if train_cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
                )
            else:
                grad_norm = 0.0

            scaler.step(optimizer)
            scaler.update()

            done_step = step + 1
            if done_step % train_cfg.log_interval == 0 or done_step == train_cfg.max_steps:
                dt = max(time.perf_counter() - t_interval, 1e-6)
                tok_s = tokens_since_log / dt
                train_row = {
                    "type": "train",
                    "step": done_step,
                    "loss": round(accum_loss, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tokens_per_sec": round(tok_s, 1),
                    "elapsed_s": round(time.perf_counter() - t0_all, 3),
                }
                log_f.write(json.dumps(train_row) + "\n")
                log_f.flush()
                tokens_since_log = 0
                t_interval = time.perf_counter()

            if done_step % train_cfg.eval_interval == 0 or done_step == train_cfg.max_steps:
                eval_ctx = make_autocast_ctx(device, dtype)
                losses = estimate_loss(
                    model,
                    train_sample_fn,
                    val_sample_fn,
                    train_cfg.batch_size,
                    train_cfg.eval_steps,
                    device,
                    eval_ctx,
                )
                row = {
                    "type": "eval",
                    "step": done_step,
                    "train_loss": round(losses["train"], 5),
                    "val_loss": round(losses["val"], 5),
                    "val_ppl": round(math.exp(min(losses["val"], 20.0)), 3),
                    "lr": lr,
                    "elapsed_s": round(time.perf_counter() - t0_all, 3),
                }
                history.append(row)
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if verbose:
                    print(
                        f"  step {done_step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                        f"ppl {row['val_ppl']:7.2f} | lr {lr:.2e} | gnorm {grad_norm:.2f}"
                    )

                if train_cfg.save_best and losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    save_checkpoint(
                        out_dir / "best.pt",
                        model,
                        model_cfg,
                        optimizer=optimizer,
                        step=done_step,
                        best_val_loss=best_val_loss,
                        history=history,
                        tokenizer_path=tokenizer_path,
                    )

        if train_cfg.save_last:
            save_checkpoint(
                out_dir / "last.pt",
                model,
                model_cfg,
                optimizer=optimizer,
                step=train_cfg.max_steps,
                best_val_loss=best_val_loss,
                history=history,
                tokenizer_path=tokenizer_path,
            )

    total_time_s = time.perf_counter() - t0_all
    try:
        save_training_plot(metrics_path, out_dir / "training_curves.png", title=title)
    except Exception:
        pass

    final_eval = history[-1] if history else {}
    summary = {
        "title": title,
        "arch": model_cfg.arch,
        "steps": train_cfg.max_steps,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 3),
        "final_train_loss": final_eval.get("train_loss"),
        "final_val_loss": final_eval.get("val_loss"),
        "total_time_s": round(total_time_s, 2),
        "total_tokens": train_cfg.max_steps * tokens_per_step,
        "avg_tokens_per_sec": round((train_cfg.max_steps * tokens_per_step) / max(total_time_s, 1e-6), 1),
        "checkpoint_best": str(out_dir / "best.pt"),
        "metrics_path": str(metrics_path),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
