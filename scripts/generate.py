#!/usr/bin/env python3
"""CLI story generator with KV-cache streaming, sampling controls, and optional control tags."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.data import format_control_prompt  # noqa: E402
from storyforge.inference import stream_generate  # noqa: E402
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.utils import load_checkpoint, resolve_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stories with a StoryForge-SLM checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Once upon a time, there was a little")
    parser.add_argument("--theme", type=str, default=None, help="Optional SFT control tag (e.g. forest, ocean, magic, space).")
    parser.add_argument("--mood", type=str, default=None, help="Optional SFT control tag (e.g. happy, kind, brave, curious).")
    parser.add_argument("--length", type=str, default=None, help="Optional SFT control tag (short, medium, long).")
    parser.add_argument("--dialogue", type=str, default=None, help="Optional SFT control tag (yes, no).")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--rep-penalty", type=float, default=1.05)
    parser.add_argument("--no-kv-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, model_cfg, ckpt = load_checkpoint(args.ckpt, device=device)
    tok_path = args.tokenizer or ckpt.get("tokenizer_path")
    if not tok_path:
        raise ValueError("Tokenizer path not found in checkpoint; pass --tokenizer.")
    tokenizer = load_tokenizer(tok_path)

    attrs = {}
    if args.length:
        attrs["length"] = args.length
    if args.dialogue:
        attrs["dialogue"] = args.dialogue
    if args.theme:
        attrs["theme"] = args.theme
    if args.mood:
        attrs["mood"] = args.mood
    prompt = format_control_prompt(attrs) if attrs else args.prompt

    print(f"[model] arch={model_cfg.arch} | device={device} | kv_cache={not args.no_kv_cache}")
    print(f"[prompt] {prompt}\n---")
    if not attrs:
        print(prompt, end="", flush=True)

    last_ev = None
    for ev in stream_generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        use_kv_cache=not args.no_kv_cache,
        seed=args.seed,
    ):
        print(ev["token_text"], end="", flush=True)
        last_ev = ev
    print("\n---")
    if last_ev:
        print(
            f"[stats] tokens={last_ev['step']} | prefill={last_ev['prefill_ms']}ms | "
            f"speed={last_ev['tokens_per_sec']} tok/s | eos={last_ev['is_eos']}"
        )


if __name__ == "__main__":
    main()
