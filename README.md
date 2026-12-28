# SLM_StoryForge

**A modern, production-style Small Language Model (SLM) engineering suite built from scratch on `roneneldan/TinyStories`.**

This project transforms a basic single-file GPT-2 tutorial notebook (`Vizuara_AI_Labs_Small_Language_Model_Scratch_Final.ipynb`) into a complete, modular, portfolio-grade SLM system covering the **full modern LLM/SLM lifecycle**: custom Byte-Level BPE tokenization, a Llama-3/Qwen-style architecture (**RoPE, RMSNorm, SwiGLU, GQA, QK-Norm**), bug-free pretraining with controlled ablations, **LoRA from scratch** for controllable story SFT, **O(T) KV-cached streaming inference**, **INT8 dynamic quantization**, evaluation metrics, and a zero-dependency interactive Web UI.

---

## What Changed vs. the Original Vizuara Notebook

| Area | Original Tutorial Notebook | StoryForge-SLM |
| --- | --- | --- |
| **Structure** | Single Colab `.ipynb` | Modular Python package (`src/storyforge/`), CLI scripts, configs, unit tests, turnkey Colab T4 notebook |
| **Architecture** | GPT-2 only (`LayerNorm`, `GELU`, `MHA`, learned PosEmb) | Dual suite: cleaned **GPT-2 baseline** + modern **Llama-SLM** (`RMSNorm`, `SwiGLU`, `GQA`, `RoPE`, optional `QK-Norm`) |
| **Tokenizer & Vocab** | GPT-2 `tiktoken` (`50,257` vocab) — **64.6% of a 30M model wasted in embeddings** | Custom **Byte-Level BPE** trained from scratch (`byte_bpe` pure-Python or Rust `hf_bpe`), cutting embedding share to **11–13%** (plus `tiktoken` adapter for baseline comparison) |
| **Document Boundaries** | Raw concatenation — stories bleed into each other | Explicit **`<|eos|>` document boundary tokens** + `meta.json` shard metadata |
| **LR Schedule Bug** | `learning_rate=1e-4`, `min_lr=5e-4` (LR *increased* during decay!) | Verified linear warmup + cosine decay down to `min_lr`, with a validation guard that rejects `min_lr > learning_rate` |
| **Scheduler Step Bug** | `scheduler.step()` called every micro-step *before* `optimizer.step()` | Stepped once per optimizer step, strictly *after* `optimizer.step()` |
| **Weight Decay** | Applied uniformly to biases & norms | Decoupled AdamW parameter groups: decay only on 2D+ weight tensors |
| **Post-Training** | None | **Stage-2 LoRA Controlled Story SFT** implemented from scratch (`<|ctrl|> length=...; dialogue=...; theme=...; mood=... <|story|>`) with **prompt-token loss masking (`-100`)**, adapter-only checkpointing, and weight merging |
| **Inference** | Naive O(T²) full recompute, `temp` + `top_k` only | **Exact KV-cache** (supports GQA `repeat_kv`), `top_p` (nucleus), repetition penalty, EOS stopping, **SSE streaming**, top-5 token probability & Shannon entropy inspector |
| **Optimization** | None | **INT8 dynamic quantization** benchmark (auto-selects `qnnpack`/`fbgemm`, skips tied `lm_head` to avoid duplicating embedding storage) |
| **Evaluation** | Loss curve plot only | Perplexity, **KV-cache speedup**, `distinct-1/2/3`, 4-gram repetition rate, EOS stop rate, controlled **GPT-2 vs Llama-SLM ablation** plot |
| **UI & Tests** | None | Zero-dependency interactive Web Studio (`scripts/serve.py`) + 14 unit tests verifying KV-cache equivalence, causal masking, RoPE, LoRA merge, SFT masking, and BPE round-trips |

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["roneneldan/TinyStories"] --> B["Custom Byte-Level BPE\n(4K/8K vocab + special tokens)"]
    B --> C["EOS-Bounded Shards\n(train.bin / val.bin / meta.json)"]
    C --> D["Stage 1: Pretraining\nGPT-2 Baseline vs Llama-SLM\n(RoPE, RMSNorm, SwiGLU, GQA, QK-Norm)"]
    D --> E["Stage 2: LoRA SFT (from scratch)\nAttribute-Tagged TinyStories\n(Prompt-Token Loss Masking)"]
    E --> F["Merged Checkpoint &\nKB-Sized LoRA Adapter"]
    F --> G["Inference Engine\nKV-Cache + Top-p/k + Rep Penalty\n+ INT8 Dynamic Quantization"]
    G --> H["CLI + Interactive Web Studio\n(SSE Streaming + Token Prob Inspector)"]
```

---

## Verified Model Profiles (`scripts/profile_models.py`)

Replacing the 50,257-token GPT-2 vocabulary with a domain-tuned TinyStories BPE vocabulary dramatically shifts parameters from the lookup table into actual transformer reasoning layers, while GQA slashes KV-cache memory:

| Config | Arch | Vocab | L / H / KV / D | Total Params | Non-Emb Params | Emb % | FP32 MB | INT8 Est MB | KV@Ctx (MB, FP16) |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_baseline_30m` | `gpt2` | 50,257 | 6 / 6 / 6 / 384 | 30,044,544 | 10,647,552 | **64.6%** | 114.61 | 28.65 | 2.250 |
| `llama_modern_15m` | `llama` | 4,096 | 8 / 6 / 2 / 384 | 14,163,328 | 12,590,464 | **11.1%** | 54.03 | 13.51 | 1.000 |
| `llama_modern_30m` | `llama` | 8,192 | 10 / 8 / 2 / 512 | 32,386,816 | 28,192,512 | **12.9%** | 123.55 | 30.89 | 2.500 |
| `smoke_cpu` | `llama` | 512 | 4 / 4 / 2 / 128 | 804,224 | 738,688 | **8.2%** | 3.07 | 0.77 | 0.125 |

> Notice that `llama_modern_15m` has **more non-embedding transformer capacity (12.6M vs 10.6M)** than the 30M GPT-2 baseline at **less than half the total parameter count** and **55.6% smaller KV-cache per token** (`4,096 B` vs `9,216 B`).

---

## Verified Local Smoke Results

All commands below were verified locally on an Apple M2 (CPU, `torch 2.4.0`) using the bundled 16-story offline fixture (`data/sample_stories.txt`) strictly to validate the full end-to-end engineering pipeline. For real story generation quality and generalization ablations on `roneneldan/TinyStories`, run [`notebooks/StoryForge_SLM_Colab.ipynb`](notebooks/StoryForge_SLM_Colab.ipynb) on a free Colab T4 GPU.

| Metric (`smoke_cpu`, 80 steps, seed 42) | GPT-2 Baseline | Llama-SLM (Modern) | Delta |
| --- | ---: | ---: | ---: |
| Total Params | 875,264 | 804,224 | -71,040 (-8.1%) |
| Train Loss (step 80) | 2.8232 | 1.3132 | -1.5100 |
| Best Val Loss (12-story fixture) | 4.4634 | 4.7292 | +0.2658 (overfits faster on 1,960 toks) |
| KV-Cache / Token (FP16) | 2,048 B | 1,024 B | **-50.0%** |
| KV-Cache Decode Speedup (64 new toks) | 2.05× | **2.54×** | — |
| FP32 → INT8 Model Size (`qnnpack`) | 3.36 MB → 1.12 MB | 3.08 MB → 1.02 MB | **3.02× compression** (size only; slower on CPU at this tiny scale) |

![Controlled Ablation](results/ablation_comparison.png)

Stage-2 LoRA smoke run (`rank=8`, `alpha=16`, 20 steps on `llama`):
- **Trainable params:** `74,752 / 878,976` (**8.50%**)
- **Adapter artifact size:** `310.0 KB`
- **Val perplexity:** `101.85` → `94.56`

---

## Quickstart

### 1. Run Unit Tests (Zero Extra Dependencies)
```bash
python3 -m unittest discover -s tests -v
```
Covers: causal masking, **exact KV-cache numerical equivalence** (both `gpt2` and GQA `llama`), RMSNorm, tied weight counting, pure-Python Byte-Level BPE round-trip + special tokens, EOS-bounded shards, SFT prompt-token loss masking, LoRA zero-init + merge equivalence + adapter reload, cosine LR bug guard, optimizer weight-decay grouping, greedy KV-cache generation equivalence, checkpoint round-trip, and INT8 quantization.

### 2. Full Run on Real `roneneldan/TinyStories` (Recommended on Colab T4 / GPU)
Install optional data dependencies:
```bash
pip install -e ".[data]"
```
Prepare data, train custom 8K BPE tokenizer, and run the controlled ablation:
```bash
python3 scripts/prepare_data.py \
    --source hf \
    --tokenizer hf_bpe \
    --vocab-size 8192 \
    --max-train-stories 200000 \
    --max-val-stories 5000 \
    --out-dir data/tinystories_8k

python3 scripts/ablate.py \
    --config configs/llama_modern_15m.json \
    --data-dir data/tinystories_8k \
    --max-steps 1000
```
Or simply open [`notebooks/StoryForge_SLM_Colab.ipynb`](notebooks/StoryForge_SLM_Colab.ipynb) in Google Colab!

### 3. Stage-2 LoRA Controlled Story SFT
```bash
python3 scripts/finetune_lora.py \
    --base-ckpt runs/ablation/llama/best.pt \
    --tokenizer data/tinystories_8k/tokenizer.json \
    --source hf --max-stories 10000 --rank 8 --alpha 16 --max-steps 400
```

### 4. Evaluate, Quantize & Serve
```bash
# Evaluation report (perplexity, KV-cache speedup, distinct-n, repetition)
python3 scripts/evaluate.py --ckpt runs/ablation/llama/best.pt --data-dir data/tinystories_8k

# FP32 vs INT8 dynamic quantization benchmark
python3 scripts/benchmark_quant.py --ckpt runs/ablation/llama/best.pt --data-dir data/tinystories_8k

# CLI controlled generation with streaming
python3 scripts/generate.py --ckpt runs/lora_sft/merged_sft.pt --theme magic --mood brave --length medium --dialogue yes

# Launch zero-dependency interactive Web Studio (SSE streaming + top-5 token probability inspector)
python3 scripts/serve.py --ckpt runs/lora_sft/merged_sft.pt --port 7860
```

---

## Project Layout

```text
storyforge-slm/
├── configs/
│   ├── gpt2_baseline_30m.json      # Cleaned-up Vizuara GPT-2 baseline (vocab=50257)
│   ├── llama_modern_15m.json       # Modern RoPE+RMSNorm+SwiGLU+GQA+QK-Norm (vocab=4096)
│   ├── llama_modern_30m.json       # Flagship Colab T4 SLM (vocab=8192, ctx=512)
│   └── smoke_cpu.json              # Fast local/CI verification config
├── src/storyforge/
│   ├── config.py                   # Typed configs + validation guards
│   ├── models.py                   # GPT2Baseline, LlamaSLM, KVCache
│   ├── tokenizer.py                # ByteBPETokenizer, HFBpeTokenizer, TiktokenGPT2Tokenizer
│   ├── data.py                     # TinyStories loader, EOS shards, attribute tagger, SFT dataset
│   ├── lora.py                     # LoRA from scratch (inject, merge, adapter save/load)
│   ├── trainer.py                  # Bug-free cosine LR trainer, weight decay groups, resume, telemetry
│   ├── inference.py                # KV-cached streaming, top-k/top-p/rep penalty, prob inspector
│   ├── eval.py                     # Perplexity, KV-cache speedup, diversity/rep, INT8 quantization
│   └── utils.py                    # Device/dtype detection, profiler, checkpoints, plotters
├── scripts/                        # CLI entrypoints + zero-dep interactive Web UI (serve.py)
├── notebooks/StoryForge_SLM_Colab.ipynb
├── results/                        # Saved profiles, ablation JSON/MD, comparison PNG
├── data/sample_stories.txt         # Offline synthetic fixture for tests/--demo
└── tests/test_storyforge.py        # 14 unit tests
```
