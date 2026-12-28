#!/usr/bin/env python3
"""Full evaluation report: perplexity, KV-cache speedup, diversity & repetition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.data import MemmapBatchSampler  # noqa: E402
from storyforge.eval import (  # noqa: E402
    benchmark_kv_cache_speedup,
    evaluate_generation_quality,
    evaluate_perplexity,
)
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.utils import count_parameters, load_checkpoint, resolve_device  # noqa: E402

DEFAULT_PROMPTS = [
    "Once upon a time, there was a little",
    "One sunny morning, a brave puppy",
    "In a cozy house near the forest,",
    "Mia found a shiny magic",
    "The little duck swam across the",
    "Every night, a curious owl watched the",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a StoryForge-SLM checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "prepared"))
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--kv-runs", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, model_cfg, ckpt = load_checkpoint(args.ckpt, device=device)
    tok_path = args.tokenizer or ckpt.get("tokenizer_path")
    tokenizer = load_tokenizer(tok_path)

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    val_sampler = MemmapBatchSampler(data_dir / "val.bin", model_cfg.block_size, dtype=meta.get("dtype", "uint16"), seed=123)

    ppl = evaluate_perplexity(model, val_sampler.sample, batch_size=16, eval_steps=args.eval_steps, device=device)
    kv = benchmark_kv_cache_speedup(model, tokenizer, max_new_tokens=args.max_new_tokens, runs=args.kv_runs)
    gen = evaluate_generation_quality(model, tokenizer, DEFAULT_PROMPTS, max_new_tokens=args.max_new_tokens)

    report = {
        "checkpoint": args.ckpt,
        "arch": model_cfg.arch,
        "device": str(device),
        "params": count_parameters(model),
        "perplexity": ppl,
        "kv_cache_benchmark": kv,
        "generation_quality": gen,
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
