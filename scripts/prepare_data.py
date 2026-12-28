#!/usr/bin/env python3
"""Prepare EOS-bounded binary shards and train a custom tokenizer for TinyStories."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.data import (  # noqa: E402
    build_binary_shards,
    load_stories_from_txt,
    load_tinystories_hf,
)
from storyforge.tokenizer import (  # noqa: E402
    ByteBPETokenizer,
    HFBpeTokenizer,
    TiktokenGPT2Tokenizer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories shards & tokenizer.")
    parser.add_argument(
        "--source",
        choices=["hf", "txt"],
        default="hf",
        help="Dataset source: 'hf' downloads roneneldan/TinyStories; 'txt' reads a local file.",
    )
    parser.add_argument(
        "--txt-path",
        type=str,
        default=str(ROOT / "data" / "sample_stories.txt"),
        help="Local text corpus path when --source txt.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["byte_bpe", "hf_bpe", "tiktoken"],
        default="byte_bpe",
        help="Tokenizer backend to build/use.",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-train-stories", type=int, default=50000)
    parser.add_argument("--max-val-stories", type=int, default=2000)
    parser.add_argument("--tokenizer-sample-stories", type=int, default=20000)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "prepared"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.source == "hf":
        print(f"[data] Loading roneneldan/TinyStories (train max={args.max_train_stories}, val max={args.max_val_stories})...")
        train_stories = load_tinystories_hf("train", max_stories=args.max_train_stories, streaming=args.streaming)
        val_stories = load_tinystories_hf("validation", max_stories=args.max_val_stories, streaming=args.streaming)
    else:
        print(f"[data] Loading local stories from {args.txt_path}...")
        all_stories = load_stories_from_txt(args.txt_path)
        rng.shuffle(all_stories)
        if len(all_stories) < 2:
            raise ValueError("Need at least 2 stories in local txt corpus.")
        split_idx = max(1, int(len(all_stories) * 0.8))
        train_stories = all_stories[:split_idx]
        val_stories = all_stories[split_idx:]
        print(f"[data] Split {len(all_stories)} stories -> {len(train_stories)} train / {len(val_stories)} val")

    # Train or initialize tokenizer
    tok_sample = train_stories[: args.tokenizer_sample_stories]
    if args.tokenizer == "byte_bpe":
        print(f"[tok] Training pure-Python ByteBPETokenizer (vocab_size={args.vocab_size}) on {len(tok_sample)} stories...")
        tokenizer = ByteBPETokenizer.train(tok_sample, vocab_size=args.vocab_size)
    elif args.tokenizer == "hf_bpe":
        print(f"[tok] Training Rust HF BPE tokenizer (vocab_size={args.vocab_size}) on {len(tok_sample)} stories...")
        tokenizer = HFBpeTokenizer.train(tok_sample, vocab_size=args.vocab_size)
    else:
        print("[tok] Using OpenAI tiktoken GPT-2 tokenizer (vocab_size=50257)...")
        tokenizer = TiktokenGPT2Tokenizer()

    tok_path = out_dir / "tokenizer.json"
    tokenizer.save(tok_path)
    print(f"[tok] Saved tokenizer -> {tok_path} (actual vocab_size={tokenizer.vocab_size})")

    meta = build_binary_shards(train_stories, val_stories, tokenizer, out_dir)
    meta["tokenizer_path"] = str(tok_path)
    meta["source"] = args.source
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[done] Binary shards created:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
