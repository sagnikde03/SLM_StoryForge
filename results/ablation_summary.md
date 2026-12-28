# Ablation Summary: GPT-2 Baseline vs Modern Llama-SLM

Config: `smoke_cpu` | Steps: `80` | Vocab: `512` | Context: `128` | Seed: `42`

| Metric | GPT-2 Baseline | Llama-SLM (Modern) | Delta |
| --- | ---: | ---: | ---: |
| Total Params | 875,264 | 804,224 | -71,040 |
| Best Val Loss | 4.4634 | 4.7292 | +0.2658 |
| Best Val Perplexity | 86.78 | 113.21 | +26.43 |
| KV-Cache / Token (FP16) | 2,048 B | 1,024 B | -50.0% |
| KV-Cache Decode Speedup | 2.05x | 2.54x | — |
| FP32 Model Size | 3.36 MB | 3.08 MB | — |
| INT8 Model Size | 1.12 MB | 1.02 MB | — |
| INT8 Compression | 3.00x | 3.02x | — |
