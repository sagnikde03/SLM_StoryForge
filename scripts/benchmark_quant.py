#!/usr/bin/env python3
"""Benchmark FP32 vs PyTorch Dynamic INT8 Quantization on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.data import MemmapBatchSampler  # noqa: E402
from storyforge.eval import benchmark_int8_quantization  # noqa: E402
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.utils import load_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP32 vs INT8 dynamic quantization.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--eval-steps", type=int, default=8)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    model, model_cfg, ckpt = load_checkpoint(args.ckpt, device="cpu")
    tok_path = args.tokenizer or ckpt.get("tokenizer_path")
    tokenizer = load_tokenizer(tok_path)

    val_fn = None
    if args.data_dir:
        d = Path(args.data_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        val_fn = MemmapBatchSampler(d / "val.bin", model_cfg.block_size, dtype=meta.get("dtype", "uint16"), seed=7).sample

    report = benchmark_int8_quantization(
        model,
        tokenizer,
        val_sample_fn=val_fn,
        max_new_tokens=args.max_new_tokens,
        eval_steps=args.eval_steps,
    )
    print(json.dumps(report, indent=2))
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
