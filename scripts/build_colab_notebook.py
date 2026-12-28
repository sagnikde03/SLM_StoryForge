#!/usr/bin/env python3
"""Generate the turnkey Google Colab T4 notebook for StoryForge-SLM."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    md(
        "# StoryForge-SLM: Modern Small Language Model Lab on TinyStories\n\n"
        "A production-grade upgrade over the basic GPT-2 TinyStories notebook. On a single free **Colab T4 GPU**, this notebook:\n\n"
        "1. Downloads **`roneneldan/TinyStories`** from HuggingFace\n"
        "2. Trains a custom **8,192-vocab Byte-Level BPE** tokenizer (cutting embedding waste from **64%** down to **~13%**!) with explicit `<|eos|>` story boundaries\n"
        "3. Runs a **controlled ablation**: GPT-2 baseline (`LayerNorm + GELU + MHA + Learned PosEmb`) vs **Modern Llama-style SLM (`RMSNorm + SwiGLU + GQA + RoPE + QK-Norm`)**\n"
        "4. Runs **Stage-2 LoRA Controlled Story SFT** from scratch (`<|ctrl|> length=...; dialogue=...; theme=...; mood=... <|story|> ... <|eos|>`) with prompt-token loss masking\n"
        "5. Benchmarks **KV-cache decode speedup**, **perplexity**, **diversity/repetition**, and **INT8 dynamic quantization**\n"
        "6. Streams generated stories with live **top-5 token probability** inspection\n"
    ),
    md("## 1. Environment Check & Install Dependencies"),
    code(
        "!pip -q install torch numpy matplotlib datasets tokenizers tiktoken tqdm\n"
        "import torch\n"
        "print('PyTorch:', torch.__version__)\n"
        "print('CUDA available:', torch.cuda.is_available())\n"
        "if torch.cuda.is_available():\n"
        "    print('GPU:', torch.cuda.get_device_name(0))\n"
    ),
    md(
        "## 2. Mount or Clone `storyforge-slm`\n"
        "If you uploaded this repo to Google Drive or GitHub, set the path below so `src/` and `scripts/` are importable."
    ),
    code(
        "import os\n"
        "# Option A: If running inside a cloned GitHub repo, leave as '.'\n"
        "# Option B: Uncomment to clone from your fork:\n"
        "# !git clone https://github.com/sagnikde03/storyforge-slm.git\n"
        "# %cd storyforge-slm\n"
        "assert os.path.exists('src/storyforge'), 'Upload or clone the storyforge-slm repo first!'\n"
        "print('Working directory ready:', os.getcwd())\n"
    ),
    md("## 3. Profile Architectures (Parameter Waste & KV-Cache Footprint)"),
    code("!python3 scripts/profile_models.py"),
    md(
        "## 4. Download `roneneldan/TinyStories`, Train Custom 8K BPE Tokenizer, Build EOS-Bounded Shards\n"
        "Adjust `--max-train-stories` upward (up to `2119719` for the full dataset!) based on your Colab session time."
    ),
    code(
        "!python3 scripts/prepare_data.py \\\n"
        "    --source hf \\\n"
        "    --tokenizer hf_bpe \\\n"
        "    --vocab-size 8192 \\\n"
        "    --max-train-stories 200000 \\\n"
        "    --max-val-stories 5000 \\\n"
        "    --tokenizer-sample-stories 50000 \\\n"
        "    --out-dir data/tinystories_8k"
    ),
    md(
        "## 5. Controlled Ablation: GPT-2 Baseline vs Modern Llama-SLM\n"
        "Both architectures train on the **exact same token shards, seed, context length, batch size, and fixed cosine LR schedule** (fixing the inverted `min_lr > lr` bug from the original Vizuara notebook!)."
    ),
    code(
        "!python3 scripts/ablate.py \\\n"
        "    --config configs/llama_modern_15m.json \\\n"
        "    --data-dir data/tinystories_8k \\\n"
        "    --max-steps 1000 \\\n"
        "    --device auto \\\n"
        "    --out-dir runs/t4_ablation \\\n"
        "    --results-dir results/t4_ablation"
    ),
    code(
        "from IPython.display import Image, display, Markdown\n"
        "with open('results/t4_ablation/ablation_summary.md') as f:\n"
        "    display(Markdown(f.read()))\n"
        "display(Image('results/t4_ablation/ablation_comparison.png'))"
    ),
    md("## 6. Train Flagship 30M Llama-SLM on TinyStories (Optional Longer Run)"),
    code(
        "# Uncomment to train the flagship ~32M Llama-SLM (RoPE + RMSNorm + SwiGLU + GQA 8Q/2KV + QK-Norm)\n"
        "# !python3 scripts/train.py \\\n"
        "#     --config configs/llama_modern_30m.json \\\n"
        "#     --data-dir data/tinystories_8k \\\n"
        "#     --out-dir runs/llama_30m_tinystories"
    ),
    md(
        "## 7. Stage-2 LoRA Controlled Story SFT (From Scratch!)\n"
        "Extracts control tags (`length`, `dialogue`, `theme`, `mood`) directly from TinyStories, injects LoRA adapters into Q/K/V/O/MLP projections, masks prompt tokens (`-100`) so loss only applies to story completions, and saves both a **KB-sized adapter** and a **merged standalone checkpoint**."
    ),
    code(
        "!python3 scripts/finetune_lora.py \\\n"
        "    --base-ckpt runs/t4_ablation/llama/best.pt \\\n"
        "    --tokenizer data/tinystories_8k/tokenizer.json \\\n"
        "    --source hf \\\n"
        "    --max-stories 10000 \\\n"
        "    --rank 8 \\\n"
        "    --alpha 16 \\\n"
        "    --max-steps 400 \\\n"
        "    --device auto \\\n"
        "    --out-dir runs/lora_sft_t4"
    ),
    md("## 8. Full Evaluation: Perplexity, KV-Cache Speedup, Diversity & INT8 Quantization"),
    code(
        "!python3 scripts/evaluate.py \\\n"
        "    --ckpt runs/t4_ablation/llama/best.pt \\\n"
        "    --data-dir data/tinystories_8k \\\n"
        "    --out-json results/t4_eval_llama.json\n"
        "!python3 scripts/benchmark_quant.py \\\n"
        "    --ckpt runs/t4_ablation/llama/best.pt \\\n"
        "    --data-dir data/tinystories_8k \\\n"
        "    --out-json results/t4_quant_llama.json"
    ),
    md("## 9. Generate Controlled & Freeform Stories (with KV-Cache Streaming)"),
    code(
        "!python3 scripts/generate.py \\\n"
        "    --ckpt runs/lora_sft_t4/merged_sft.pt \\\n"
        "    --tokenizer data/tinystories_8k/tokenizer.json \\\n"
        "    --theme magic --mood brave --length medium --dialogue yes \\\n"
        "    --temperature 0.75 --top-p 0.92 --max-new-tokens 200"
    ),
    code(
        "!python3 scripts/generate.py \\\n"
        "    --ckpt runs/t4_ablation/llama/best.pt \\\n"
        "    --tokenizer data/tinystories_8k/tokenizer.json \\\n"
        "    --prompt \"Once upon a time there was a pumpkin.\" \\\n"
        "    --temperature 0.75 --top-p 0.92 --max-new-tokens 200"
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_path = ROOT / "notebooks" / "StoryForge_SLM_Colab.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells)")
