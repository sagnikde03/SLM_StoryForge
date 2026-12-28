#!/usr/bin/env python3
"""Controlled side-by-side ablation: GPT-2 Baseline vs Modern Llama-SLM.

Runs both architectures on the EXACT same dataset shards, seed, context length,
batch size, step budget, and LR schedule — producing:
- results/ablation_results.json
- results/ablation_summary.md
- results/ablation_comparison.png
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.config import load_experiment_config  # noqa: E402
from storyforge.data import MemmapBatchSampler  # noqa: E402
from storyforge.eval import benchmark_int8_quantization, benchmark_kv_cache_speedup  # noqa: E402
from storyforge.models import build_model  # noqa: E402
from storyforge.tokenizer import load_tokenizer  # noqa: E402
from storyforge.trainer import run_training  # noqa: E402
from storyforge.utils import (  # noqa: E402
    count_parameters,
    estimate_kv_cache_bytes_per_token,
    load_checkpoint,
)


def _plot_ablation(results: dict, out_png: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-storyforge")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"gpt2": "#64748b", "llama": "#2563eb"}
    labels = {"gpt2": "GPT-2 Baseline (MHA+LN+GELU)", "llama": "Llama-SLM (GQA+RoPE+RMS+SwiGLU)"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    for arch, r in results.items():
        steps, val_loss, val_ppl = [], [], []
        with open(r["summary"]["metrics_path"], "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "eval":
                    steps.append(row["step"])
                    val_loss.append(row["val_loss"])
                    val_ppl.append(row["val_ppl"])
        axes[0].plot(steps, val_loss, label=labels[arch], color=colors[arch], linewidth=2.2)
        axes[1].plot(steps, val_ppl, label=labels[arch], color=colors[arch], linewidth=2.2)

    axes[0].set_title("Validation Loss")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Perplexity (Lower is Better)")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Bar chart: KV-cache bytes/token & KV-cache speedup
    archs = list(results.keys())
    kv_kb = [results[a]["kv_bytes_per_tok_fp16"] / 1024.0 for a in archs]
    speedups = [results[a]["kv_bench"]["speedup_x"] for a in archs]
    x = range(len(archs))
    bars = axes[2].bar(x, kv_kb, color=[colors[a] for a in archs], width=0.55)
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels([a.upper() for a in archs])
    axes[2].set_ylabel("KV-Cache / Token (KB, FP16)")
    axes[2].set_title("KV-Cache Footprint & Decode Speedup")
    axes[2].set_ylim(0, max(kv_kb) * 1.28)
    axes[2].grid(axis="y", alpha=0.3)
    for bar, sp in zip(bars, speedups):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.2f} KB\n({sp:.2f}x KV speedup)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    fig.suptitle("StoryForge-SLM Controlled Ablation: GPT-2 vs Modern Llama-SLM", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT-2 vs Llama-SLM controlled ablation.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "smoke_cpu.json"))
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "prepared"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "ablation"))
    parser.add_argument("--results-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    name, base_mcfg, base_tcfg = load_experiment_config(args.config)
    if args.max_steps is not None:
        base_tcfg.max_steps = args.max_steps
    base_tcfg.device = args.device

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    tok_path = meta.get("tokenizer_path", str(data_dir / "tokenizer.json"))
    tokenizer = load_tokenizer(tok_path)
    base_mcfg.vocab_size = int(meta["vocab_size"])
    dtype = meta.get("dtype", "uint16")

    results = {}
    for arch in ("gpt2", "llama"):
        mcfg = copy.deepcopy(base_mcfg)
        tcfg = copy.deepcopy(base_tcfg)
        mcfg.arch = arch
        if arch == "gpt2":
            mcfg.n_kv_head = mcfg.n_head
            mcfg.bias = True
            mcfg.qk_norm = False
        else:
            mcfg.bias = False
            mcfg.qk_norm = True

        train_sampler = MemmapBatchSampler(data_dir / "train.bin", mcfg.block_size, dtype=dtype, seed=tcfg.seed)
        val_sampler = MemmapBatchSampler(data_dir / "val.bin", mcfg.block_size, dtype=dtype, seed=tcfg.seed + 1)
        model = build_model(mcfg)
        pstats = count_parameters(model)

        run_dir = Path(args.out_dir) / arch
        summary = run_training(
            model=model,
            model_cfg=mcfg,
            train_cfg=tcfg,
            train_sample_fn=train_sampler.sample,
            val_sample_fn=val_sampler.sample,
            out_dir=run_dir,
            tokenizer_path=tok_path,
            title=f"{name} [{arch.upper()}]",
        )

        best_model, _, _ = load_checkpoint(run_dir / "best.pt", device="cpu")
        kv_bench = benchmark_kv_cache_speedup(best_model, tokenizer, max_new_tokens=64, runs=2)
        quant = benchmark_int8_quantization(
            best_model, tokenizer, val_sample_fn=val_sampler.sample, max_new_tokens=48, eval_steps=6
        )

        results[arch] = {
            "model_config": mcfg.to_dict(),
            "params": pstats,
            "kv_bytes_per_tok_fp16": estimate_kv_cache_bytes_per_token(mcfg, bytes_per_elem=2),
            "summary": summary,
            "kv_bench": kv_bench,
            "quant": quant,
        }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "ablation_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write markdown summary table
    g, l = results["gpt2"], results["llama"]
    kv_saving = 100.0 * (1.0 - l["kv_bytes_per_tok_fp16"] / g["kv_bytes_per_tok_fp16"])
    md = "\n".join(
        [
            "# Ablation Summary: GPT-2 Baseline vs Modern Llama-SLM",
            "",
            f"Config: `{name}` | Steps: `{base_tcfg.max_steps}` | Vocab: `{base_mcfg.vocab_size}` | "
            f"Context: `{base_mcfg.block_size}` | Seed: `{base_tcfg.seed}`",
            "",
            "| Metric | GPT-2 Baseline | Llama-SLM (Modern) | Delta |",
            "| --- | ---: | ---: | ---: |",
            f"| Total Params | {g['params']['total']:,} | {l['params']['total']:,} | {l['params']['total'] - g['params']['total']:+,} |",
            f"| Best Val Loss | {g['summary']['best_val_loss']:.4f} | {l['summary']['best_val_loss']:.4f} | {l['summary']['best_val_loss'] - g['summary']['best_val_loss']:+.4f} |",
            f"| Best Val Perplexity | {g['summary']['best_val_ppl']:.2f} | {l['summary']['best_val_ppl']:.2f} | {l['summary']['best_val_ppl'] - g['summary']['best_val_ppl']:+.2f} |",
            f"| KV-Cache / Token (FP16) | {g['kv_bytes_per_tok_fp16']:,} B | {l['kv_bytes_per_tok_fp16']:,} B | -{kv_saving:.1f}% |",
            f"| KV-Cache Decode Speedup | {g['kv_bench']['speedup_x']:.2f}x | {l['kv_bench']['speedup_x']:.2f}x | — |",
            f"| FP32 Model Size | {g['quant']['fp32_size_mb']:.2f} MB | {l['quant']['fp32_size_mb']:.2f} MB | — |",
            f"| INT8 Model Size | {g['quant']['int8_size_mb']:.2f} MB | {l['quant']['int8_size_mb']:.2f} MB | — |",
            f"| INT8 Compression | {g['quant']['compression_ratio_x']:.2f}x | {l['quant']['compression_ratio_x']:.2f}x | — |",
            "",
        ]
    )
    md_path = results_dir / "ablation_summary.md"
    md_path.write_text(md, encoding="utf-8")

    png_path = results_dir / "ablation_comparison.png"
    _plot_ablation(results, png_path)
    print("\n" + md)
    print(f"[saved] {json_path}\n[saved] {md_path}\n[saved] {png_path}")


if __name__ == "__main__":
    main()
