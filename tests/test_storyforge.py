"""Comprehensive unit tests for StoryForge-SLM (runs with stdlib unittest or pytest)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from storyforge.config import LoRAConfig, ModelConfig, TrainConfig  # noqa: E402
from storyforge.data import (  # noqa: E402
    ControlledSFTDataset,
    build_binary_shards,
    extract_story_attributes,
    format_control_prompt,
    load_stories_from_txt,
)
from storyforge.eval import benchmark_int8_quantization  # noqa: E402
from storyforge.inference import generate_text, stream_generate  # noqa: E402
from storyforge.lora import (  # noqa: E402
    inject_lora,
    load_lora_adapter,
    lora_trainable_summary,
    merge_lora_inplace,
    save_lora_adapter,
)
from storyforge.models import RMSNorm, build_model  # noqa: E402
from storyforge.tokenizer import ByteBPETokenizer, load_tokenizer  # noqa: E402
from storyforge.trainer import configure_optimizer, get_cosine_lr  # noqa: E402
from storyforge.utils import count_parameters, load_checkpoint, save_checkpoint  # noqa: E402


def _tiny_cfg(arch: str = "llama") -> ModelConfig:
    return ModelConfig(
        arch=arch,
        vocab_size=320,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2 if arch == "llama" else 4,
        n_embd=64,
        multiple_of=16,
        dropout=0.0,
        bias=(arch == "gpt2"),
        qk_norm=(arch == "llama"),
        tie_embeddings=True,
    )


class TestArchitectures(unittest.TestCase):
    def test_forward_and_loss_both_archs(self) -> None:
        for arch in ("gpt2", "llama"):
            cfg = _tiny_cfg(arch)
            model = build_model(cfg).eval()
            x = torch.randint(0, cfg.vocab_size, (2, 12))
            y = torch.randint(0, cfg.vocab_size, (2, 12))
            logits, loss = model(x, y)
            self.assertEqual(logits.shape, (2, 12, cfg.vocab_size))
            self.assertIsNotNone(loss)
            self.assertTrue(torch.isfinite(loss))

    def test_causal_masking_strict(self) -> None:
        for arch in ("gpt2", "llama"):
            cfg = _tiny_cfg(arch)
            model = build_model(cfg).eval()
            x1 = torch.randint(0, cfg.vocab_size, (1, 16))
            x2 = x1.clone()
            x2[0, 10:] = (x2[0, 10:] + 7) % cfg.vocab_size
            l1, _ = model(x1, return_all_logits=True)
            l2, _ = model(x2, return_all_logits=True)
            torch.testing.assert_close(l1[:, :10, :], l2[:, :10, :], atol=1e-5, rtol=1e-5)

    def test_kv_cache_exact_equivalence(self) -> None:
        torch.manual_seed(0)
        for arch in ("gpt2", "llama"):
            cfg = _tiny_cfg(arch)
            model = build_model(cfg).eval()
            seq = torch.randint(0, cfg.vocab_size, (1, 15))
            full_logits, _ = model(seq, return_all_logits=True)

            # Prefill first 9 tokens, then decode remaining 6 one token at a time
            cache = model.create_kv_cache()
            prefill_logits, _ = model(seq[:, :9], kv_cache=cache)
            torch.testing.assert_close(
                prefill_logits, full_logits[:, [8], :], atol=1e-5, rtol=1e-5
            )
            for pos in range(9, 15):
                step_logits, _ = model(seq[:, pos : pos + 1], kv_cache=cache)
                torch.testing.assert_close(
                    step_logits, full_logits[:, [pos], :], atol=1e-5, rtol=1e-5
                )

    def test_rmsnorm_unit_variance(self) -> None:
        norm = RMSNorm(32)
        x = torch.randn(4, 5, 32) * 7.0
        y = norm(x)
        rms = y.pow(2).mean(dim=-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)

    def test_tied_weight_count_no_double_count(self) -> None:
        cfg = _tiny_cfg("llama")
        model = build_model(cfg)
        stats = count_parameters(model)
        self.assertEqual(stats["total"], sum({id(p): p.numel() for p in model.parameters()}.values()))


class TestTokenizerAndData(unittest.TestCase):
    def test_byte_bpe_roundtrip_and_specials(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=360)
        sample = '<|ctrl|> length=short; theme=forest <|story|> Once upon a time, "hello!" 123 — yay! <|eos|>'
        ids = tok.encode(sample)
        self.assertEqual(tok.decode(ids), sample)
        self.assertIn(tok.ctrl_id, ids)
        self.assertIn(tok.story_id, ids)
        self.assertIn(tok.eos_id, ids)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tok.json"
            tok.save(p)
            reloaded = load_tokenizer(p)
            self.assertEqual(reloaded.decode(reloaded.encode(sample)), sample)

    def test_eos_bounded_shards(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=320)
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_binary_shards(stories[:6], stories[6:9], tok, tmp)
            self.assertTrue(meta["eos_bounded"])
            self.assertEqual(meta["train_stories"], 6)
            import numpy as np

            arr = np.fromfile(Path(tmp) / "train.bin", dtype=np.uint16)
            self.assertEqual(int(arr[-1]), tok.eos_id)
            self.assertEqual(int((arr == tok.eos_id).sum()), 6)

    def test_sft_prompt_loss_masking(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=340)
        ds = ControlledSFTDataset(stories[:4], tok, block_size=128)
        x, y = ds.sample(2, torch.device("cpu"))
        self.assertEqual(x.shape, y.shape)
        # Prefix must contain masked -100 targets
        self.assertEqual(int(y[0, 0].item()), -100)
        # Story targets must exist (not all -100)
        self.assertTrue((y[0] != -100).any().item())

        attrs = extract_story_attributes(stories[0])
        prompt = format_control_prompt(attrs)
        self.assertTrue(prompt.startswith("<|ctrl|>"))
        self.assertTrue(prompt.rstrip().endswith("<|story|>"))


class TestLoRA(unittest.TestCase):
    def test_lora_zero_init_merge_and_save(self) -> None:
        cfg = _tiny_cfg("llama")
        model = build_model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 10))
        base_out, _ = model(x, return_all_logits=True)

        lcfg = LoRAConfig(rank=4, alpha=8.0, dropout=0.0)
        inject_lora(model, lcfg)
        stats = lora_trainable_summary(model)
        self.assertGreater(stats["trainable_params"], 0)
        self.assertLess(stats["trainable_pct"], 25.0)

        # Zero-init B means identical output immediately after injection
        lora_out, _ = model(x, return_all_logits=True)
        torch.testing.assert_close(base_out, lora_out, atol=1e-6, rtol=1e-6)

        # Perturb B and check merge equivalence
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.fill_(0.05)

        unmerged_out, _ = model(x, return_all_logits=True)
        self.assertFalse(torch.allclose(base_out, unmerged_out))

        with tempfile.TemporaryDirectory() as tmp:
            ap = Path(tmp) / "adapter.pt"
            save_lora_adapter(model, lcfg, ap)

            # Reload onto fresh base model
            fresh = build_model(cfg).eval()
            fresh.load_state_dict(
                {k: v for k, v in load_checkpoint_state(cfg, model).items()}, strict=False
            )
            load_lora_adapter(fresh, ap)
            reloaded_out, _ = fresh(x, return_all_logits=True)
            torch.testing.assert_close(unmerged_out, reloaded_out, atol=1e-5, rtol=1e-5)

        merge_lora_inplace(model)
        merged_out, _ = model(x, return_all_logits=True)
        torch.testing.assert_close(unmerged_out, merged_out, atol=1e-5, rtol=1e-5)


def load_checkpoint_state(cfg: ModelConfig, lora_model: torch.nn.Module) -> dict:
    """Helper to recover base weights from a LoRA-wrapped model for reload testing."""
    out = {}
    for k, v in lora_model.state_dict().items():
        if ".lora_" in k:
            continue
        out[k.replace(".base.", ".")] = v
    return out


class TestTrainingAndInference(unittest.TestCase):
    def test_lr_schedule_and_bug_guard(self) -> None:
        # Must reject Vizuara's inverted min_lr > lr bug
        with self.assertRaises(ValueError):
            TrainConfig(learning_rate=1e-4, min_lr=5e-4).validate()

        lr_start = get_cosine_lr(0, 100, 1e-3, 1e-4, 10)
        lr_peak = get_cosine_lr(9, 100, 1e-3, 1e-4, 10)
        lr_mid = get_cosine_lr(55, 100, 1e-3, 1e-4, 10)
        lr_end = get_cosine_lr(100, 100, 1e-3, 1e-4, 10)
        self.assertLess(lr_start, lr_peak)
        self.assertAlmostEqual(lr_peak, 1e-3, places=7)
        self.assertGreater(lr_peak, lr_mid)
        self.assertGreater(lr_mid, lr_end)
        self.assertAlmostEqual(lr_end, 1e-4, places=7)

    def test_optimizer_weight_decay_groups(self) -> None:
        model = build_model(_tiny_cfg("llama"))
        opt = configure_optimizer(model, learning_rate=1e-3, weight_decay=0.1)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertTrue(all(p.dim() >= 2 for p in opt.param_groups[0]["params"]))
        self.assertTrue(all(p.dim() < 2 for p in opt.param_groups[1]["params"]))

    def test_greedy_generate_kv_cache_matches_no_cache(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=320)
        cfg = _tiny_cfg("llama")
        cfg.vocab_size = tok.vocab_size
        model = build_model(cfg).eval()

        r_no = generate_text(model, tok, "Once upon", max_new_tokens=16, temperature=0.0, use_kv_cache=False, stop_on_eos=False)
        r_kv = generate_text(model, tok, "Once upon", max_new_tokens=16, temperature=0.0, use_kv_cache=True, stop_on_eos=False)
        self.assertEqual(r_no["completion"], r_kv["completion"])

    def test_stream_inspector_and_checkpoint_roundtrip(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=320)
        cfg = _tiny_cfg("llama")
        cfg.vocab_size = tok.vocab_size
        model = build_model(cfg).eval()

        events = list(stream_generate(model, tok, "One day", max_new_tokens=5, inspect_top_k=3, stop_on_eos=False, seed=1))
        self.assertEqual(len(events), 5)
        self.assertEqual(len(events[0]["top_candidates"]), 3)
        self.assertIn("entropy_bits", events[0])

        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "ckpt.pt"
            save_checkpoint(cp, model, cfg, step=7, best_val_loss=2.5)
            loaded, lcfg, meta = load_checkpoint(cp, device="cpu")
            self.assertEqual(meta["step"], 7)
            self.assertEqual(lcfg.arch, "llama")
            x = torch.randint(0, cfg.vocab_size, (1, 8))
            a, _ = model(x)
            b, _ = loaded(x)
            torch.testing.assert_close(a, b)

    def test_int8_quantization_runs(self) -> None:
        stories = load_stories_from_txt(ROOT / "data" / "sample_stories.txt")
        tok = ByteBPETokenizer.train(stories, vocab_size=320)
        cfg = _tiny_cfg("llama")
        cfg.vocab_size = tok.vocab_size
        model = build_model(cfg).eval()
        rep = benchmark_int8_quantization(model, tok, max_new_tokens=10)
        self.assertLess(rep["int8_size_mb"], rep["fp32_size_mb"])
        self.assertGreater(rep["compression_ratio_x"], 1.0)


if __name__ == "__main__":
    unittest.main()
