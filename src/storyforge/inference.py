"""KV-cached inference engine with modern sampling and token-probability inspection."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: List[int], penalty: float
) -> torch.Tensor:
    """Apply HuggingFace-style repetition penalty to seen token IDs."""
    if penalty == 1.0 or not generated_ids:
        return logits
    out = logits.clone()
    seen = list(set(generated_ids))
    idx = torch.tensor(seen, dtype=torch.long, device=logits.device)
    vals = out[idx]
    out[idx] = torch.where(vals < 0, vals * penalty, vals / penalty)
    return out


def filter_top_k_top_p(
    logits: torch.Tensor, top_k: Optional[int] = None, top_p: float = 1.0
) -> torch.Tensor:
    """Filter 1D logits vector using top-k and nucleus (top-p) sampling."""
    out = logits.clone()
    if top_k is not None and 0 < top_k < out.size(-1):
        thresh = torch.topk(out, top_k).values[-1]
        out[out < thresh] = float("-inf")
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(out, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        # Always keep at least the highest-probability token
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        indices_to_remove = sorted_indices[remove]
        out[indices_to_remove] = float("-inf")
    return out


def _top_candidates(
    probs: torch.Tensor, tokenizer, k: int = 5
) -> Tuple[List[Dict[str, Any]], float]:
    """Return top-k token probability candidates and Shannon entropy (bits)."""
    eps = 1e-12
    entropy = float(-(probs * torch.log2(probs.clamp_min(eps))).sum().item())
    topk = min(k, probs.size(-1))
    vals, idxs = torch.topk(probs, topk)
    cands = []
    for p, tid in zip(vals.tolist(), idxs.tolist()):
        cands.append(
            {
                "id": int(tid),
                "token": tokenizer.decode([int(tid)], skip_special_tokens=False),
                "prob": round(float(p), 4),
            }
        )
    return cands, round(entropy, 3)


@torch.inference_mode()
def stream_generate(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: float = 0.92,
    repetition_penalty: float = 1.05,
    use_kv_cache: bool = True,
    stop_on_eos: bool = True,
    inspect_top_k: int = 0,
    seed: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield generated tokens incrementally with timing and optional probability stats."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    block_size = model.config.block_size
    eos_id = int(tokenizer.eos_id)

    if seed is not None:
        torch.manual_seed(seed)

    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        prompt_ids = [int(getattr(tokenizer, "bos_id", eos_id))]
    if len(prompt_ids) >= block_size:
        prompt_ids = prompt_ids[-(block_size - 1) :]

    generated_ids: List[int] = list(prompt_ids)
    t_start = time.perf_counter()

    kv_cache = model.create_kv_cache() if use_kv_cache else None
    t_prefill_start = time.perf_counter()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _ = model(inp, kv_cache=kv_cache)
    prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0
    next_logits = logits[0, -1, :]

    try:
        for step in range(max_new_tokens):
            penalized = apply_repetition_penalty(next_logits, generated_ids, repetition_penalty)
            if temperature <= 0.0:
                probs_raw = F.softmax(penalized, dim=-1)
                next_id = int(torch.argmax(probs_raw).item())
                top_cands, entropy = (
                    _top_candidates(probs_raw, tokenizer, inspect_top_k)
                    if inspect_top_k > 0
                    else ([], 0.0)
                )
            else:
                scaled = penalized / temperature
                filtered = filter_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered, dim=-1)
                top_cands, entropy = (
                    _top_candidates(probs, tokenizer, inspect_top_k)
                    if inspect_top_k > 0
                    else ([], 0.0)
                )
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            hit_eos = stop_on_eos and next_id == eos_id
            generated_ids.append(next_id)
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            new_count = step + 1

            event: Dict[str, Any] = {
                "step": new_count,
                "token_id": next_id,
                "token_text": "" if hit_eos else tokenizer.decode([next_id], skip_special_tokens=True),
                "is_eos": hit_eos,
                "tokens_per_sec": round(new_count / elapsed, 2),
                "prefill_ms": round(prefill_ms, 2),
            }
            if inspect_top_k > 0:
                event["top_candidates"] = top_cands
                event["entropy_bits"] = entropy
            yield event

            if hit_eos:
                break

            # Advance sequence: handle sliding window if reaching block_size
            if use_kv_cache and kv_cache is not None:
                if kv_cache.seq_len >= block_size:
                    # Context full: reset cache and re-prefill recent window cleanly
                    kv_cache.reset()
                    ctx = generated_ids[-(block_size - 1) :]
                    inp = torch.tensor([ctx], dtype=torch.long, device=device)
                else:
                    inp = torch.tensor([[next_id]], dtype=torch.long, device=device)
                logits, _ = model(inp, kv_cache=kv_cache)
            else:
                ctx = generated_ids[-block_size:]
                inp = torch.tensor([ctx], dtype=torch.long, device=device)
                logits, _ = model(inp, kv_cache=None)
            next_logits = logits[0, -1, :]
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def generate_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: float = 0.92,
    repetition_penalty: float = 1.05,
    use_kv_cache: bool = True,
    stop_on_eos: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Non-streaming convenience wrapper returning text and latency stats."""
    t0 = time.perf_counter()
    pieces: List[str] = []
    n_tok = 0
    hit_eos = False
    prefill_ms = 0.0
    for ev in stream_generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        use_kv_cache=use_kv_cache,
        stop_on_eos=stop_on_eos,
        seed=seed,
    ):
        pieces.append(ev["token_text"])
        n_tok = ev["step"]
        hit_eos = ev["is_eos"]
        prefill_ms = ev["prefill_ms"]
    total_s = max(time.perf_counter() - t0, 1e-6)
    completion = "".join(pieces)
    return {
        "prompt": prompt,
        "completion": completion,
        "full_text": prompt + completion,
        "new_tokens": n_tok,
        "hit_eos": hit_eos,
        "use_kv_cache": use_kv_cache,
        "prefill_ms": round(prefill_ms, 2),
        "total_ms": round(total_s * 1000.0, 2),
        "tokens_per_sec": round(n_tok / total_s, 2),
    }
