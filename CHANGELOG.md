# Changelog

All notable changes to ACI Next will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Gradient accumulation**: Optimizer step never executed when `gradient_accumulation_steps > 1` because `self.step` started at 0 and only incremented inside the modulo block. Added separate `self.micro_step` counter.
- **Checkpoint loading**: PyTorch 2.6+ defaults `weights_only=True`, which blocked loading `ACIConfig` objects. Added `add_safe_globals()` and `weights_only=False`.
- **`GradScaler` argument**: `GradScaler('cuda')` passed `'cuda'` as the `enabled` positional argument, not `device`. Changed to `GradScaler(device='cuda')`.
- **`AdamW(fused=True)` on CPU**: `fused=True` is CUDA-only. Changed to `fused=torch.cuda.is_available()`.
- **`torch.compile` order**: `torch.compile` was called after `DDP` wrapping. Changed to compile before DDP wrapping.
- **`autocast` device type**: `autocast('cuda', ...)` hardcoded device type, breaking on CPU. Changed to `autocast(self.device.type, ...)`.
- **EOS token hardcoded**: Generation used hardcoded EOS ID `2` instead of reading from tokenizer. Changed to read `eos_token_id` from the tokenizer.
- **Evaluation logits shape mismatch**: `reasoned_logits` has shape `[B, 1, vocab_size]`; slicing `[:, :-1]` yielded `[B, 0, vocab_size]`, mismatching `labels[:, 1:]`. Changed to use `outputs.loss` directly.

### Changed

- Removed commented-out code (`channels_last` block) from `trainer.py`
- Enhanced comments across `model.py` and `trainer.py` to explain WHY, not WHAT
- Added `huge` preset to `aci-export` CLI choices (was missing)
- Added `--steps` CLI argument to `aci-train` for overriding max training steps

## [1.0.0] - 2026-11-17

### Added

- Initial release of ACI Next v1.0.0
- Integrated cognitive LLM with 6 neural cognitive modules:
  - Working Memory (bounded, recency-ordered buffer)
  - Persistent Memory (associative key-value store)
  - Reasoning (multi-step iterative attention with ACT halting)
  - Planning (autoregressive action planning with value estimation)
  - Metacognition (confidence calibration, uncertainty estimation)
  - Generation (hypothesis generation with novelty scoring)
- JSON output contract — native JSON-structured responses on every generation
- Curriculum learning — 5 ordered training stages (micro comprehension → integrated autonomy)
- Modern Transformer backbone — RoPE, RMSNorm, SwiGLU, GQA, Flash Attention 2
- Optional MoE (Mixture of Experts) layers
- Multi-GPU training via DistributedDataParallel (DDP) with `torchrun`
- TPU support (v2, v3, v4, v5e presets)
- Safetensors model export (secure, no pickle deserialization vulnerability)
- SHA-256 checksums for distribution integrity verification
- Hugging Face dataset downloader with curriculum stage selection
- Dataset adapters for JSONL, JSON, CSV, Parquet formats
- DataProcessor with deduplication, filtering, train/val/test splitting, sharding
- UnifiedTrainingDataset with capability-weighted sampling and DDP-aware sharding
- ManifestManager for dataset tracking and versioning
- CLI commands: `aci-train`, `aci-infer`, `aci-download`, `aci-export`
- Python package entry point: `python -m aci.cli.<command>`
- VRAM-tiered presets: tiny (2GB), small (6GB), base (16GB), medium (24GB), large (48GB), huge (128GB)
- T4-optimized preset (16GB VRAM)
- Mixed precision: BF16/FP16, gradient checkpointing
- Soul.md persona/system prompt integration
- Comprehensive README with installation, usage, configuration, CLI reference, troubleshooting
- MIT License

### Removed

- Alpaca dataset (CC-BY-NC-4.0 — non-commercial only)
- Dolly dataset (CC-BY-SA-3.0 — share-alike)
