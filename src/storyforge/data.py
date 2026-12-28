"""Data pipeline for TinyStories: EOS-bounded memmap shards & controlled SFT formatting.

Key improvements over the original Vizuara notebook:
1. Inserts `<|eos|>` between every story so stories never bleed across boundaries.
2. Stores dataset metadata (`meta.json`) alongside binary shards (`train.bin`, `val.bin`).
3. Supports both streaming HuggingFace `roneneldan/TinyStories` and local `.txt` files.
4. Automatically derives control metadata (`length`, `dialogue`, `theme`, `mood`) directly
   from TinyStories for Stage-2 LoRA Controlled Story SFT with prompt-token loss masking.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

THEME_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "forest": ("forest", "woods", "tree", "trees", "bear", "squirrel", "bird", "deer", "owl"),
    "ocean": ("ocean", "sea", "beach", "boat", "fish", "whale", "shell", "water", "wave"),
    "magic": ("magic", "wizard", "fairy", "castle", "dragon", "wand", "sparkle", "spell"),
    "space": ("space", "moon", "star", "stars", "rocket", "planet", "astronaut", "sky"),
    "home": ("mom", "dad", "mother", "father", "kitchen", "bed", "house", "room", "family"),
    "animals": ("dog", "cat", "puppy", "kitten", "bunny", "rabbit", "duck", "frog", "lion"),
    "adventure": ("map", "treasure", "bridge", "mountain", "cave", "journey", "climb", "explore"),
}

MOOD_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "happy": ("happy", "smile", "smiled", "laughed", "joy", "excited", "fun", "glad", "loved"),
    "kind": ("share", "shared", "helped", "kind", "friend", "hug", "hugged", "sorry", "thank"),
    "brave": ("brave", "scared", "afraid", "dark", "courage", "hero", "rescue", "safe"),
    "curious": ("wonder", "wondered", "found", "curious", "shiny", "secret", "strange", "mystery"),
}


def load_stories_from_txt(path: str | Path, max_stories: Optional[int] = None) -> List[str]:
    """Load stories separated by blank lines or `<|endoftext|>` markers."""
    raw = Path(path).read_text(encoding="utf-8")
    if "<|endoftext|>" in raw:
        chunks = raw.split("<|endoftext|>")
    else:
        chunks = re.split(r"\n\s*\n", raw)
    stories = []
    for ch in chunks:
        s = ch.strip()
        # Ignore comment header lines in fixture files
        if not s or s.startswith("#"):
            continue
        stories.append(s)
        if max_stories is not None and len(stories) >= max_stories:
            break
    return stories


def load_tinystories_hf(
    split: str = "train", max_stories: Optional[int] = None, streaming: bool = False
) -> List[str]:
    """Load stories from `roneneldan/TinyStories` on HuggingFace."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is not installed. Install with: pip install datasets"
        ) from exc

    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=streaming)
    stories: List[str] = []
    for ex in ds:
        text = (ex.get("text") or "").strip()
        if text:
            stories.append(text)
            if max_stories is not None and len(stories) >= max_stories:
                break
    return stories


def extract_story_attributes(story: str) -> Dict[str, str]:
    """Deterministically extract control tags from a TinyStories example."""
    words = re.findall(r"[A-Za-z']+", story.lower())
    n_words = len(words)
    word_set = set(words)

    if n_words < 55:
        length = "short"
    elif n_words < 120:
        length = "medium"
    else:
        length = "long"

    has_dialogue = "yes" if ('"' in story or "\u201c" in story or "said" in word_set or "asked" in word_set) else "no"

    best_theme = "general"
    best_theme_hits = 0
    for theme, kws in THEME_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in word_set)
        if hits > best_theme_hits:
            best_theme_hits = hits
            best_theme = theme

    best_mood = "happy"
    best_mood_hits = 0
    for mood, kws in MOOD_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in word_set)
        if hits > best_mood_hits:
            best_mood_hits = hits
            best_mood = mood

    return {
        "length": length,
        "dialogue": has_dialogue,
        "theme": best_theme,
        "mood": best_mood,
    }


def format_control_prompt(attrs: Dict[str, str]) -> str:
    """Format attribute dictionary into a deterministic SFT control prefix."""
    ordered = [f"{k}={attrs[k]}" for k in ("length", "dialogue", "theme", "mood") if k in attrs]
    return f"<|ctrl|> {'; '.join(ordered)} <|story|> "


def build_binary_shards(
    train_stories: Sequence[str],
    val_stories: Sequence[str],
    tokenizer,
    out_dir: str | Path,
) -> Dict:
    """Tokenize stories with explicit EOS boundaries and write memmap `.bin` shards."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    eos_id = int(tokenizer.eos_id)

    def _write_split(stories: Sequence[str], filename: str) -> int:
        ids_all: List[int] = []
        for s in stories:
            ids = tokenizer.encode(s, add_bos=False, add_eos=False)
            if not ids:
                continue
            ids_all.extend(ids)
            ids_all.append(eos_id)
        arr = np.asarray(ids_all, dtype=dtype)
        arr.tofile(out_dir / filename)
        return int(arr.size)

    n_train_tokens = _write_split(train_stories, "train.bin")
    n_val_tokens = _write_split(val_stories, "val.bin")

    meta = {
        "tokenizer_backend": getattr(tokenizer, "backend_name", "unknown"),
        "vocab_size": int(tokenizer.vocab_size),
        "eos_id": eos_id,
        "dtype": str(np.dtype(dtype)),
        "train_stories": len(train_stories),
        "val_stories": len(val_stories),
        "train_tokens": n_train_tokens,
        "val_tokens": n_val_tokens,
        "eos_bounded": True,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class MemmapBatchSampler:
    """Efficient memory-mapped random batch sampler for pretraining."""

    def __init__(
        self,
        bin_path: str | Path,
        block_size: int,
        dtype: str = "uint16",
        seed: int = 42,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.block_size = block_size
        self.dtype = np.dtype(dtype)
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        if len(self.data) <= block_size + 1:
            raise ValueError(
                f"Shard {self.bin_path} has only {len(self.data)} tokens; "
                f"need > block_size + 1 ({block_size + 1})."
            )
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.data)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.block_size - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.data[i : i + self.block_size] for i in starts]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in starts]).astype(np.int64)
        xt = torch.from_numpy(x)
        yt = torch.from_numpy(y)
        if device.type == "cuda":
            return xt.pin_memory().to(device, non_blocking=True), yt.pin_memory().to(
                device, non_blocking=True
            )
        return xt.to(device), yt.to(device)


class ControlledSFTDataset:
    """In-memory SFT dataset with prompt-token loss masking (`ignore_index=-100`).

    Each example formats a TinyStories item as:
        <|ctrl|> length=...; dialogue=...; theme=...; mood=... <|story|> {story} <|eos|>
    Loss is masked to -100 on all prefix/control tokens and padding so the model
    is trained purely to follow the control spec and emit the story + EOS.
    """

    def __init__(
        self,
        stories: Sequence[str],
        tokenizer,
        block_size: int,
        seed: int = 42,
    ) -> None:
        self.block_size = block_size
        self.pad_id = int(getattr(tokenizer, "pad_id", tokenizer.eos_id))
        self.eos_id = int(tokenizer.eos_id)
        self.examples: List[Tuple[List[int], List[int]]] = []
        self.rng = random.Random(seed)

        for story in stories:
            attrs = extract_story_attributes(story)
            prompt = format_control_prompt(attrs)
            p_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
            s_ids = tokenizer.encode(story, add_bos=False, add_eos=True)
            full = (p_ids + s_ids)[: block_size + 1]
            if len(full) < len(p_ids) + 4:
                continue
            x = full[:-1]
            y = full[1:]
            # Mask prompt tokens (shift by -1 because targets are shifted left by 1)
            mask_len = max(0, len(p_ids) - 1)
            y_masked = [-100 if i < mask_len else tok for i, tok in enumerate(y)]
            self.examples.append((x, y_masked))

        if not self.examples:
            raise ValueError("ControlledSFTDataset produced 0 valid examples.")

    def __len__(self) -> int:
        return len(self.examples)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = [self.rng.choice(self.examples) for _ in range(batch_size)]
        max_len = min(self.block_size, max(len(x) for x, _ in batch))
        xs = np.full((batch_size, max_len), self.pad_id, dtype=np.int64)
        ys = np.full((batch_size, max_len), -100, dtype=np.int64)
        for i, (x, y) in enumerate(batch):
            L = min(len(x), max_len)
            xs[i, :L] = x[:L]
            ys[i, :L] = y[:L]
        return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
