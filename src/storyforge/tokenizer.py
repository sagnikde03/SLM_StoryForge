"""Tokenizers for StoryForge-SLM.

Provides three interchangeable backends behind one uniform interface:
1. `byte_bpe`: Pure-Python Byte-Level BPE trainer & codec (zero external deps,
   custom TinyStories vocabulary, special control tokens for Stage-2 SFT).
2. `hf_bpe`: Fast Rust `tokenizers` library wrapper for training on full 2.1M
   TinyStories in seconds on Colab/GPU.
3. `tiktoken`: OpenAI GPT-2 50,257-token baseline wrapper for direct comparison
   with the original Vizuara notebook.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|ctrl|>",
    "<|story|>",
]

# GPT-2 style pre-tokenization pattern (works cleanly with stdlib `re`)
_PRETOK_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _split_with_specials(text: str, special_tokens: List[str]) -> List[Tuple[bool, str]]:
    """Split text into (is_special, chunk) tuples."""
    if not special_tokens:
        return [(False, text)]
    escaped = [re.escape(tok) for tok in sorted(special_tokens, key=len, reverse=True)]
    pat = re.compile("(" + "|".join(escaped) + ")")
    parts = pat.split(text)
    special_set = set(special_tokens)
    out: List[Tuple[bool, str]] = []
    for p in parts:
        if not p:
            continue
        out.append((p in special_set, p))
    return out


class ByteBPETokenizer:
    """Pure-Python Byte-Level BPE tokenizer with special token support.

    Every byte 0..255 always exists in the vocab, so encoding is lossless
    with zero <unk> tokens even on unseen characters or punctuation.
    """

    def __init__(
        self,
        merges: Optional[List[Tuple[int, int]]] = None,
        special_tokens: Optional[List[str]] = None,
    ) -> None:
        self.special_tokens: List[str] = list(special_tokens or SPECIAL_TOKENS)
        self.merges: Dict[Tuple[int, int], int] = {}
        self.merge_order: List[Tuple[int, int]] = []
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_to_id: Dict[str, int] = {}
        self.id_to_special: Dict[int, str] = {}

        if merges:
            for pair in merges:
                new_id = 256 + len(self.merge_order)
                self.merges[tuple(pair)] = new_id
                self.merge_order.append(tuple(pair))
                self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

        self._register_specials()

    def _register_specials(self) -> None:
        self.special_to_id.clear()
        self.id_to_special.clear()
        base = 256 + len(self.merge_order)
        for offset, tok in enumerate(self.special_tokens):
            tid = base + offset
            self.special_to_id[tok] = tid
            self.id_to_special[tid] = tok

    @property
    def backend_name(self) -> str:
        return "byte_bpe"

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merge_order) + len(self.special_tokens)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def ctrl_id(self) -> int:
        return self.special_to_id["<|ctrl|>"]

    @property
    def story_id(self) -> int:
        return self.special_to_id["<|story|>"]

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        special_tokens: Optional[List[str]] = None,
        min_pair_freq: int = 2,
    ) -> "ByteBPETokenizer":
        """Train BPE merges on `texts` until reaching `vocab_size`."""
        specials = list(special_tokens or SPECIAL_TOKENS)
        min_vocab = 256 + len(specials)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size ({vocab_size}) must be >= {min_vocab}.")
        num_merges = vocab_size - min_vocab

        # Count unique pre-tokenized word chunks for fast training
        chunk_counts: Counter = Counter()
        for text in texts:
            for is_special, seg in _split_with_specials(text, specials):
                if is_special:
                    continue
                for chunk in _PRETOK_PATTERN.findall(seg):
                    chunk_counts[tuple(chunk.encode("utf-8"))] += 1

        # Store as list of [token_ids, freq]
        words: List[Tuple[List[int], int]] = [
            (list(seq), freq) for seq, freq in chunk_counts.items()
        ]
        merges: List[Tuple[int, int]] = []

        for merge_idx in range(num_merges):
            pair_stats: Counter = Counter()
            for seq, freq in words:
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_stats[(seq[i], seq[i + 1])] += freq
            if not pair_stats:
                break
            best_pair, best_freq = pair_stats.most_common(1)[0]
            if best_freq < min_pair_freq:
                break

            new_id = 256 + merge_idx
            merges.append(best_pair)
            a, b = best_pair
            new_words: List[Tuple[List[int], int]] = []
            for seq, freq in words:
                if len(seq) < 2 or a not in seq:
                    new_words.append((seq, freq))
                    continue
                merged: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_words.append((merged, freq))
            words = new_words

        return cls(merges=merges, special_tokens=specials)

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        ids = list(chunk_bytes)
        if len(ids) < 2 or not self.merges:
            return ids
        while len(ids) >= 2:
            # Find the lowest-rank (earliest learned) mergeable pair
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self.merges[best_pair]
            a, b = best_pair
            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allowed_special: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        if allowed_special:
            segments = _split_with_specials(text, self.special_tokens)
        else:
            segments = [(False, text)]
        for is_special, seg in segments:
            if is_special:
                ids.append(self.special_to_id[seg])
            else:
                for chunk in _PRETOK_PATTERN.findall(seg):
                    ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        raw = bytearray()
        parts: List[str] = []

        def flush() -> None:
            if raw:
                parts.append(raw.decode("utf-8", errors="replace"))
                raw.clear()

        for tid in ids:
            tid = int(tid)
            if tid in self.id_to_special:
                if not skip_special_tokens:
                    flush()
                    parts.append(self.id_to_special[tid])
            elif tid in self.vocab:
                raw.extend(self.vocab[tid])
        flush()
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": "byte_bpe",
            "special_tokens": self.special_tokens,
            "merges": [list(p) for p in self.merge_order],
            "vocab_size": self.vocab_size,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls(merges=merges, special_tokens=payload["special_tokens"])


class TiktokenGPT2Tokenizer:
    """Wrapper around OpenAI tiktoken GPT-2 encoding (50,257 vocab baseline)."""

    def __init__(self) -> None:
        try:
            import tiktoken  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "tiktoken is not installed. Install with: pip install tiktoken"
            ) from exc
        self._enc = tiktoken.get_encoding("gpt2")

    @property
    def backend_name(self) -> str:
        return "tiktoken"

    @property
    def vocab_size(self) -> int:
        return 50257

    @property
    def eos_id(self) -> int:
        return self._enc.eot_token  # 50256

    @property
    def bos_id(self) -> int:
        return self._enc.eot_token

    @property
    def pad_id(self) -> int:
        return self._enc.eot_token

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self._enc.encode_ordinary(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        filtered = [int(i) for i in ids if not (skip_special_tokens and int(i) == self.eos_id)]
        return self._enc.decode(filtered)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"backend": "tiktoken", "encoding": "gpt2", "vocab_size": self.vocab_size}, f)


class HFBpeTokenizer:
    """Fast Rust-backed HuggingFace `tokenizers` BPE wrapper (recommended for full 2.1M TinyStories)."""

    def __init__(self, tok) -> None:
        self._tok = tok
        self.special_tokens = list(SPECIAL_TOKENS)

    @property
    def backend_name(self) -> str:
        return "hf_bpe"

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return int(self._tok.token_to_id("<|pad|>"))

    @property
    def bos_id(self) -> int:
        return int(self._tok.token_to_id("<|bos|>"))

    @property
    def eos_id(self) -> int:
        return int(self._tok.token_to_id("<|eos|>"))

    @property
    def ctrl_id(self) -> int:
        return int(self._tok.token_to_id("<|ctrl|>"))

    @property
    def story_id(self) -> int:
        return int(self._tok.token_to_id("<|story|>"))

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8192) -> "HFBpeTokenizer":
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "HuggingFace tokenizers is not installed. Install with: pip install tokenizers"
            ) from exc

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = path.with_suffix(".hf.json")
        self._tok.save(str(raw_path))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"backend": "hf_bpe", "hf_file": raw_path.name, "vocab_size": self.vocab_size},
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "HFBpeTokenizer":
        from tokenizers import Tokenizer  # type: ignore

        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        tok = Tokenizer.from_file(str(path.parent / meta["hf_file"]))
        return cls(tok)


def load_tokenizer(path: str | Path):
    """Auto-load any saved StoryForge tokenizer JSON."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    backend = meta.get("backend", "byte_bpe")
    if backend == "byte_bpe":
        return ByteBPETokenizer.load(path)
    if backend == "hf_bpe":
        return HFBpeTokenizer.load(path)
    if backend == "tiktoken":
        return TiktokenGPT2Tokenizer()
    raise ValueError(f"Unknown tokenizer backend: {backend!r}")
