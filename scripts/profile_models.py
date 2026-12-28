#!/usr/bin/env python3
"""Compare parameter efficiency, embedding waste, FLOPs/tok, and KV-cache across configs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.config import load_experiment_config  # noqa: E402
from storyforge.utils import profile_model_config  # noqa: E402


def main() -> None:
    cfg_dir = ROOT / "configs"
    rows = []
    for p in sorted(cfg_dir.glob("*.json")):
        name, mcfg, _ = load_experiment_config(p)
        prof = profile_model_config(mcfg)
        prof["config"] = name
        rows.append(prof)

    headers = [
        "Config",
        "Arch",
        "Vocab",
        "L/H/KV/D",
        "Total Params",
        "Emb %",
        "FP32 MB",
        "INT8 MB",
        "KV@Ctx (MB)",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        shape = f"{r['n_layer']}/{r['n_head']}/{r['n_kv_head']}/{r['n_embd']}"
        print(
            f"| {r['config']} | {r['arch']} | {r['vocab_size']:,} | {shape} | "
            f"{r['total_params']:,} | {r['embedding_pct']:.1f}% | {r['fp32_size_mb']:.2f} | "
            f"{r['int8_est_mb']:.2f} | {r['kv_cache_mb_bs1_fp16']:.3f} |"
        )

    out_path = ROOT / "results" / "model_profiles.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
