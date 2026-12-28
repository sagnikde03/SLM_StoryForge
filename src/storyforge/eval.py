"""Evaluation suite: perplexity, KV-cache speedup, diversity/repetition, and INT8 quantization."""

from __future__ import annotations

import io
import math
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .inference import generate_text


@torch.inference_mode()
def evaluate_perplexity(
    model: nn.Module,
    val_sample_fn: Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 16,
    eval_steps: int = 20,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    model.eval()
    dev = device or next(model.parameters()).device
    losses: List[float] = []
    for _ in range(eval_steps):
        x, y = val_sample_fn(batch_size, dev)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    mean_loss = sum(losses) / max(len(losses), 1)
    return {
        "val_loss": round(mean_loss, 5),
        "perplexity": round(math.exp(min(mean_loss, 20.0)), 3),
    }


def _distinct_n(texts: Sequence[str], n: int) -> float:
    total = 0
    unique = set()
    for t in texts:
        toks = t.lower().split()
        for i in range(max(0, len(toks) - n + 1)):
            unique.add(tuple(toks[i : i + n]))
            total += 1
    return 0.0 if total == 0 else round(len(unique) / total, 4)


def _ngram_repetition_rate(texts: Sequence[str], n: int = 4) -> float:
    repeated = 0
    total = 0
    for t in texts:
        toks = t.lower().split()
        if len(toks) < n:
            continue
        counts = Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
        total += sum(counts.values())
        repeated += sum(c - 1 for c in counts.values() if c > 1)
    return 0.0 if total == 0 else round(repeated / total, 4)


def evaluate_generation_quality(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.92,
    repetition_penalty: float = 1.05,
    seed: int = 42,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    completions: List[str] = []
    eos_hits = 0
    lengths: List[int] = []
    tok_speeds: List[float] = []

    for i, p in enumerate(prompts):
        res = generate_text(
            model,
            tokenizer,
            p,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_kv_cache=True,
            stop_on_eos=True,
            seed=seed + i,
        )
        samples.append(res)
        completions.append(res["completion"])
        eos_hits += int(res["hit_eos"])
        lengths.append(res["new_tokens"])
        tok_speeds.append(res["tokens_per_sec"])

    return {
        "num_prompts": len(prompts),
        "distinct_1": _distinct_n(completions, 1),
        "distinct_2": _distinct_n(completions, 2),
        "distinct_3": _distinct_n(completions, 3),
        "rep_4gram_rate": _ngram_repetition_rate(completions, 4),
        "eos_stop_rate": round(eos_hits / max(len(prompts), 1), 4),
        "avg_new_tokens": round(sum(lengths) / max(len(lengths), 1), 2),
        "avg_tokens_per_sec": round(sum(tok_speeds) / max(len(tok_speeds), 1), 2),
        "samples": [
            {
                "prompt": s["prompt"],
                "completion": s["completion"],
                "new_tokens": s["new_tokens"],
                "hit_eos": s["hit_eos"],
            }
            for s in samples
        ],
    }


def benchmark_kv_cache_speedup(
    model: nn.Module,
    tokenizer,
    prompt: str = "Once upon a time, there was a little",
    max_new_tokens: int = 80,
    runs: int = 3,
) -> Dict[str, Any]:
    """Compare decode latency and tokens/sec with KV-cache OFF vs ON."""
    # Warmup
    _ = generate_text(model, tokenizer, prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=True, stop_on_eos=False)
    _ = generate_text(model, tokenizer, prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=False, stop_on_eos=False)

    no_cache_ms, cache_ms = [], []
    for _ in range(runs):
        r0 = generate_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=0.0, use_kv_cache=False, stop_on_eos=False
        )
        r1 = generate_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=0.0, use_kv_cache=True, stop_on_eos=False
        )
        no_cache_ms.append(r0["total_ms"])
        cache_ms.append(r1["total_ms"])

    avg_no = sum(no_cache_ms) / runs
    avg_ca = sum(cache_ms) / runs
    return {
        "max_new_tokens": max_new_tokens,
        "runs": runs,
        "no_cache_ms": round(avg_no, 2),
        "no_cache_tok_s": round(max_new_tokens / max(avg_no / 1000.0, 1e-6), 2),
        "kv_cache_ms": round(avg_ca, 2),
        "kv_cache_tok_s": round(max_new_tokens / max(avg_ca / 1000.0, 1e-6), 2),
        "speedup_x": round(avg_no / max(avg_ca, 1e-6), 2),
    }


def serialized_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(len(buf.getvalue()) / (1024 * 1024), 3)


def _select_quant_engine() -> Optional[str]:
    supported = list(getattr(torch.backends.quantized, "supported_engines", []))
    current = getattr(torch.backends.quantized, "engine", "none")
    if current != "none":
        return current
    for candidate in ("fbgemm", "qnnpack", "onednn"):
        if candidate in supported:
            torch.backends.quantized.engine = candidate
            return candidate
    return None


def _quantizable_linear_names(model: nn.Module) -> set:
    """Return Linear module names that do not alias the embedding weight (avoids doubling tied storage)."""
    emb_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    targets = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and id(mod.weight) not in emb_ids:
            targets.add(name)
    return targets


def benchmark_int8_quantization(
    model_fp32: nn.Module,
    tokenizer,
    val_sample_fn: Optional[Callable[[int, torch.device], Tuple[torch.Tensor, torch.Tensor]]] = None,
    prompt: str = "Once upon a time, there was a little",
    max_new_tokens: int = 64,
    eval_steps: int = 10,
) -> Dict[str, Any]:
    """Compare FP32 CPU model vs PyTorch dynamic INT8 quantized model.

    Note: Skips quantizing `lm_head` when its weight is tied to `tok_emb` so we
    never accidentally duplicate tied embedding storage.
    """
    import copy

    engine = _select_quant_engine()
    if engine is None:
        raise RuntimeError("No PyTorch quantized backend available on this system.")

    cpu = torch.device("cpu")
    fp32 = copy.deepcopy(model_fp32).to(cpu).eval()
    target_names = _quantizable_linear_names(fp32)
    int8 = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(fp32), target_names if target_names else {nn.Linear}, dtype=torch.qint8
    ).eval()

    fp32_mb = serialized_size_mb(fp32)
    int8_mb = serialized_size_mb(int8)

    # Latency benchmark
    t0 = time.perf_counter()
    r_fp = generate_text(fp32, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=0.0, stop_on_eos=False)
    t_fp = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_q = generate_text(int8, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=0.0, stop_on_eos=False)
    t_q = (time.perf_counter() - t0) * 1000.0

    out: Dict[str, Any] = {
        "engine": engine,
        "quantized_linear_layers": len(target_names),
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "compression_ratio_x": round(fp32_mb / max(int8_mb, 1e-6), 2),
        "size_reduction_pct": round(100.0 * (1.0 - int8_mb / max(fp32_mb, 1e-6)), 1),
        "fp32_ms": round(t_fp, 2),
        "fp32_tok_s": r_fp["tokens_per_sec"],
        "int8_ms": round(t_q, 2),
        "int8_tok_s": r_q["tokens_per_sec"],
        "decode_speedup_x": round(t_fp / max(t_q, 1e-6), 2),
    }

    if val_sample_fn is not None:
        p_fp = evaluate_perplexity(fp32, val_sample_fn, batch_size=8, eval_steps=eval_steps, device=cpu)
        p_q = evaluate_perplexity(int8, val_sample_fn, batch_size=8, eval_steps=eval_steps, device=cpu)
        out["fp32_ppl"] = p_fp["perplexity"]
        out["int8_ppl"] = p_q["perplexity"]
        out["ppl_delta"] = round(p_q["perplexity"] - p_fp["perplexity"], 3)

    return out
