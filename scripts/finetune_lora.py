#!/usr/bin/env python3
"""Stage-2 LoRA Controlled Story SFT on attribute-tagged TinyStories."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.config import LoRAConfig, TrainConfig  # noqa: E402
from storyforge.data import (  # noqa: E402
    ControlledSFTDataset,
    load_stories_from_txt,
    load_tinystories_hf,
)
from storyforge.lora import (  # noqa: E402
    inject_lora,
    lora_trainable_summary,
    merge_lora_inplace,
    save_lora_adapter,
)
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.trainer import run_training  # noqa: E402
from storyforge.utils import load_checkpoint, save_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Stage-2 SFT for controllable TinyStories.")
    parser.add_argument("--base-ckpt", type=str, required=True, help="Pretrained base checkpoint (best.pt).")
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer JSON path.")
    parser.add_argument("--source", choices=["hf", "txt"], default="hf")
    parser.add_argument("--txt-path", type=str, default=str(ROOT / "data" / "sample_stories.txt"))
    parser.add_argument("--max-stories", type=int, default=4000)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "lora_sft"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer)
    model, model_cfg, _ = load_checkpoint(args.base_ckpt, device="cpu")

    lora_cfg = LoRAConfig(rank=args.rank, alpha=args.alpha, dropout=0.05)
    replaced = inject_lora(model, lora_cfg)
    stats = lora_trainable_summary(model)
    print(
        f"[lora] Injected LoRA (r={args.rank}, alpha={args.alpha}) into {len(replaced)} layers | "
        f"trainable={stats['trainable_params']:,} / {stats['total_params']:,} ({stats['trainable_pct']:.2f}%)"
    )

    if args.source == "hf":
        train_stories = load_tinystories_hf("train", max_stories=args.max_stories, streaming=True)
        val_stories = load_tinystories_hf("validation", max_stories=max(100, args.max_stories // 10), streaming=True)
    else:
        all_s = load_stories_from_txt(args.txt_path)
        random.Random(42).shuffle(all_s)
        cut = max(1, int(len(all_s) * 0.8))
        train_stories, val_stories = all_s[:cut], all_s[cut:]

    train_ds = ControlledSFTDataset(train_stories, tokenizer, model_cfg.block_size, seed=42)
    val_ds = ControlledSFTDataset(val_stories, tokenizer, model_cfg.block_size, seed=99)
    print(f"[sft] Built {len(train_ds)} train / {len(val_ds)} val attribute-tagged SFT examples.")

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=1,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        eval_steps=8,
        log_interval=max(10, args.eval_interval // 2),
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=max(5, args.max_steps // 10),
        weight_decay=0.01,
        grad_clip=1.0,
        device=args.device,
    )

    summary = run_training(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        train_sample_fn=train_ds.sample,
        val_sample_fn=val_ds.sample,
        out_dir=out_dir,
        tokenizer_path=args.tokenizer,
        title="Stage-2 LoRA Controlled Story SFT",
    )

    # Export adapter and merged standalone checkpoint from the best validation checkpoint
    best_ckpt_path = out_dir / "best.pt"
    if best_ckpt_path.exists():
        dev = next(model.parameters()).device
        best_payload = torch.load(best_ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(best_payload["model_state_dict"])
        print(
            f"[lora] Loaded best checkpoint (step={best_payload.get('step')}, "
            f"val_loss={best_payload.get('best_val_loss', float('nan')):.4f}) for export."
        )

    # Save tiny adapter-only checkpoint AND merged standalone checkpoint
    adapter_path = out_dir / "lora_adapter.pt"
    save_lora_adapter(model, lora_cfg, adapter_path, extra_meta={"lora_stats": stats, "summary": summary})
    adapter_kb = adapter_path.stat().st_size / 1024.0

    merge_lora_inplace(model)
    merged_path = out_dir / "merged_sft.pt"
    save_checkpoint(merged_path, model, model_cfg, step=args.max_steps, tokenizer_path=args.tokenizer)
    print(
        f"[done] Saved LoRA adapter ({adapter_kb:.1f} KB) -> {adapter_path}\n"
        f"[done] Saved merged SFT model -> {merged_path}"
    )
    print(json.dumps({"lora_stats": stats, "summary": summary, "adapter_kb": round(adapter_kb, 1)}, indent=2))


if __name__ == "__main__":
    main()
