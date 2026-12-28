#!/usr/bin/env python3
"""Pretrain a GPT-2 baseline or Modern Llama-style SLM from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.config import load_experiment_config  # noqa: E402
from storyforge.data import MemmapBatchSampler  # noqa: E402
from storyforge.models import build_model  # noqa: E402
from storyforge.trainer import run_training  # noqa: E402
from storyforge.utils import count_parameters  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain StoryForge-SLM.")
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "prepared"))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--arch", choices=["gpt2", "llama"], default=None, help="Override model arch.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    name, model_cfg, train_cfg = load_experiment_config(args.config)
    if args.arch is not None:
        model_cfg.arch = args.arch
        if args.arch == "gpt2":
            model_cfg.n_kv_head = model_cfg.n_head
            model_cfg.bias = True
            model_cfg.qk_norm = False
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.device is not None:
        train_cfg.device = args.device

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    model_cfg.vocab_size = int(meta["vocab_size"])
    dtype = meta.get("dtype", "uint16")
    tok_path = meta.get("tokenizer_path", str(data_dir / "tokenizer.json"))

    train_sampler = MemmapBatchSampler(data_dir / "train.bin", model_cfg.block_size, dtype=dtype, seed=train_cfg.seed)
    val_sampler = MemmapBatchSampler(data_dir / "val.bin", model_cfg.block_size, dtype=dtype, seed=train_cfg.seed + 1)

    model = build_model(model_cfg)
    pstats = count_parameters(model)
    print(
        f"[model] {model_cfg.arch} | total={pstats['total']:,} params | "
        f"non_emb={pstats['non_embedding']:,} | emb={pstats['embedding_pct']}%"
    )

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"{name}_{model_cfg.arch}"
    summary = run_training(
        model=model,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        train_sample_fn=train_sampler.sample,
        val_sample_fn=val_sampler.sample,
        out_dir=out_dir,
        tokenizer_path=tok_path,
        resume_from=args.resume,
        title=f"{name} ({model_cfg.arch})",
    )
    print("[done] Training summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
