# ACI Next v1.0.0

**Artificial Cognitive Intelligence** — A modular cognitive architecture language model
with integrated neural cognitive modules. No external agent, no tool harness, no skills
registry — all cognitive capabilities live inside the transformer forward pass.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange.svg)](https://pytorch.org/)

---

## What is ACI Next?

ACI Next is a research-grade cognitive language model built on a modern Transformer
backbone (RoPE, RMSNorm, SwiGLU, GQA, Flash Attention 2) with six neural cognitive
modules integrated directly into every forward pass:

| Module | Capability |
|--------|------------|
| **Working Memory** | Bounded, recency-ordered buffer with gated read/write |
| **Persistent Memory** | Large associative key-value store with cosine-similarity retrieval |
| **Reasoning** | Multi-step iterative attention with Adaptive Computation Time (ACT) halting |
| **Planning** | Autoregressive action planning with value estimation |
| **Metacognition** | Confidence calibration, uncertainty estimation, error detection |
| **Generation** | Hypothesis generation with novelty scoring |

Every model response is emitted as a valid JSON object conforming to a strict output
contract — no external parsing required.

---

## Features

- **Cognitive architecture**: 6 integrated cognitive modules (working memory, persistent memory, reasoning, planning, metacognition, generation)
- **JSON output contract**: Native JSON-structured responses on every generation
- **Curriculum learning**: 5 ordered training stages (1–5 line comprehension → integrated autonomy)
- **Modern Transformer**: RoPE, RMSNorm, SwiGLU, GQA, Flash Attention 2, optional MoE
- **GPU optimized**: T4 preset (16GB VRAM), BF16/FP16 mixed precision, gradient checkpointing
- **Secure distribution**: Safetensors format (no pickle deserialization vulnerability)
- **Multi-platform**: CPU and GPU, Windows/Linux/macOS
- **Dataset pipeline**: Hugging Face dataset downloader, adapters for JSONL/JSON/CSV/Parquet, deduplication, sharding

---

## Installation

### Option 1: Install from source (recommended)

```bash
# Clone the repository
git clone https://github.com/notsayedarman/aci.git
cd aci

# Install core dependencies
pip install .

# Or editable install for development
pip install -e .

# Include dev tools (lint, test, format)
pip install -e ".[dev]"

# Include Weights & Biases experiment tracking
pip install -e ".[wandb]"
```

### Option 2: Quick test without installing

If you just want to test the model architecture without installing:

```bash
git clone https://github.com/notsayedarman/aci.git
cd aci
pip install -r requirements.txt
PYTHONPATH=src python -c "from aci.model import ACIModel, get_config; print('ACI imports OK')"
```

### Verify installation

```bash
# Check that CLI commands are available
aci-train --help
aci-infer --help
aci-download --help
aci-export --help

# Or use python -m
python -m aci.cli.train --help
```

---

## Supported Environments

| Environment | Instructions |
|-------------|-------------|
| **Linux** | `pip install .` (CUDA optional; CPU works) |
| **macOS** | `pip install .` (Apple Silicon supported via PyTorch MPS) |
| **Windows** | `pip install .` (CUDA via WSL2 or native CUDA) |
| **Google Colab** | See [Google Colab](#google-colab) below |
| **Kaggle Notebooks** | See [Kaggle](#kaggle-notebooks) below |
| **Jupyter Notebook/Lab** | `pip install .` then `PYTHONPATH=src jupyter lab` |
| **VS Code** | `pip install .`, select Python interpreter, use integrated terminal |
| **Servers / Cloud** | `pip install .`, use `torchrun` for multi-GPU DDP |
| **Google Cloud TPU** | `pip install torch_xla[tpu]`, then `aci-train --preset tpu_v4 --device tpu` |

---

### Google Colab

Open a new Colab notebook and run:

```python
# Install ACI Next
!git clone https://github.com/notsayedarman/aci.git
%cd aci
!pip install -e .

import sys
sys.path.insert(0, '/content/aci/src')  # src-layout package

# Verify
from aci.model import ACIModel, get_config
cfg = get_config("tiny")
cfg.device = "cpu"
model = ACIModel(cfg)
print(f"Model loaded: {model.get_num_params() / 1e6:.1f}M params")
```

### Kaggle Notebooks

1. Create a new Kaggle Notebook
2. Add the following to the first cell:

```python
!git clone https://github.com/notsayedarman/aci.git
%cd aci
!pip install -e .

import sys
sys.path.insert(0, '/kaggle/working/aci/src')  # src-layout package

from aci.model import ACIModel, get_config
cfg = get_config("tiny")
cfg.device = "cpu"
model = ACIModel(cfg)
print(f"Model loaded: {model.get_num_params() / 1e6:.1f}M params")
```

3. Set **Internet** to **On** in the notebook sidebar settings.

**Note:** If you get `ModuleNotFoundError: No module named 'aci.model'` after installing, restart the kernel or add `sys.path.insert(0, '/kaggle/working/aci/src')` before importing.

### Jupyter Notebook / Lab

```bash
pip install .
pip install jupyterlab
PYTHONPATH=src jupyter lab
```

Then in a notebook cell:

```python
from aci.model import ACIModel, get_config
from transformers import AutoTokenizer

cfg = get_config("tiny")
cfg.device = "cpu"
cfg.json_output = True
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
cfg.vocab_size = tokenizer.vocab_size

model = ACIModel(cfg)
result = model.think("Hello, how are you?", tokenizer, max_new_tokens=50)
print(result)
```

### VS Code

1. Open the project folder in VS Code
2. Open a terminal and run: `pip install -e .`
3. Select the Python interpreter in VS Code (Command Palette → "Python: Select Interpreter")
4. Run CLI commands in the integrated terminal: `aci-train --preset tiny --steps 100`

---

## Quick Start

### 1. Create a model (instant, no training)

```bash
# Create a tiny model from preset
python -c "
from aci.model import ACIModel, get_config
from transformers import AutoTokenizer

cfg = get_config('tiny')
cfg.device = 'cpu'
cfg.json_output = True
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
cfg.vocab_size = tokenizer.vocab_size

model = ACIModel(cfg)
result = model.think('What is 2+2?', tokenizer, max_new_tokens=50)
print(result)
"
```

### 2. Download training data

```bash
# Download stage 1 datasets (micro comprehension)
aci-download --stage 1

# Or download all 5 stages
aci-download
```

### 3. Train the model

```bash
# Quick test on CPU (tiny model, 100 steps)
aci-train --preset tiny --start-stage 1 --device cpu --steps 100

# T4 GPU optimized
aci-train --preset t4

# Multi-GPU (DDP)
torchrun --nproc_per_node=4 -m aci.cli.train --preset base --ddp

# Custom config file
aci-train --config my_config.json
```

### 4. Run inference

```bash
# Single prompt
aci-infer --checkpoint checkpoints/stage_1/final_model.pt --prompt "What is the capital of France?"

# Interactive mode
aci-infer --checkpoint checkpoints/stage_1/final_model.pt --interactive

# Custom sampling
aci-infer --checkpoint checkpoints/stage_1/final_model.pt --prompt "Explain quantum computing" --temperature 0.7 --top-k 50 --top-p 0.95
```

### 5. Export model for distribution

```bash
# Export to Safetensors (recommended), PyTorch, and SHA-256 checksums
aci-export --checkpoint checkpoints/stage_5/final_model.pt --output-dir dist --formats safetensors pytorch checksums

# Verify integrity
sha256sum -c dist/checksums/SHA256SUMS
```

---

## Configuration

### Model Presets

| Preset | Params | Layers | Hidden | Heads | Use Case |
|--------|--------|--------|--------|-------|----------|
| `tiny` | ~3M | 4 | 256 | 4 | Testing, CI |
| `small` | ~25M | 8 | 512 | 8 | Development |
| `base` | ~125M | 12 | 768 | 12 | Production |
| `medium` | ~350M | 16 | 1024 | 16 | Large scale |
| `large` | ~1B | 24 | 1536 | 24 | Research |
| `t4` | ~125M | 12 | 768 | 12 (4 KV) | T4 GPU (16GB VRAM) |
| `moe_small` | ~25M | 12 | 512 | 8 | MoE testing |
| `moe_base` | ~125M | 16 | 768 | 12 | MoE production |
| `huge` | ~1B+ | 32 | 2048 | 32 | Maximum scale (128GB) |
| `tpu_v2` | ~125M | 12 | 768 | 12 | TPU v2-8 (64GB HBM/core) |
| `tpu_v3` | ~350M | 16 | 1024 | 16 | TPU v3-8 (32GB HBM/core) |
| `tpu_v4` | ~1B | 24 | 1536 | 24 | TPU v4-4 (32GB HBM/core) |
| `tpu_v5e` | ~125M | 12 | 768 | 12 | TPU v5e (16GB HBM/core) |

### Custom Configuration

Create a JSON config file:

```json
{
  "vocab_size": 32000,
  "hidden_size": 768,
  "num_layers": 12,
  "num_heads": 12,
  "num_kv_heads": 4,
  "intermediate_size": 3072,
  "max_position_embeddings": 4096,
  "working_memory_slots": 8,
  "working_memory_dim": 256,
  "persistent_memory_size": 2048,
  "persistent_memory_dim": 256,
  "reasoning_depth": 4,
  "planning_horizon": 8,
  "use_moe": false,
  "bf16": true,
  "gradient_checkpointing": true,
  "json_output": true,
  "device": "cuda"
}
```

Use it with:

```bash
aci-train --config my_config.json
```

### Curriculum Stages

Training follows 5 ordered stages:

| Stage | Name | Focus | Steps |
|-------|------|-------|-------|
| 1 | Micro comprehension | 1–5 line syntax, grammar, simple QA | 25,000 |
| 2 | Structure understanding | Paragraphs, documents, code files | 50,000 |
| 3 | Combined reasoning | Math, logic, science, code | 75,000 |
| 4 | Cognitive integration | Memory, planning, metacognition | 50,000 |
| 5 | Integrated autonomy | Self-directed reasoning, self-correction | 50,000 |

Stages must be run in order. Use `--start-stage` to resume from a checkpoint.

---

## Output Contract

Every model response is valid JSON with these fields:

```json
{
  "thought": "string",
  "reasoning_trace": ["step 1", "step 2"],
  "confidence": 0.0,
  "uncertainty": 0.0,
  "actions": [],
  "skills_used": [],
  "output": "string",
  "next_step": "continue | halt | refine",
  "halt": true
}
```

Example:

```python
result = model.think("What is 2+2?", tokenizer, max_new_tokens=50)
# result is a dict with all 9 fields above
```

---

## Model Distribution

ACI Next uses a multi-format distribution strategy:

| Format | Directory | Best For |
|--------|-----------|----------|
| **Safetensors** | `dist/safetensors/` | Universal distribution, developers (recommended) |
| **PyTorch** | `dist/pytorch/` | Training, fine-tuning checkpoints |
| **Checksums** | `dist/checksums/` | SHA-256 integrity verification |

Export a trained model:

```bash
aci-export --checkpoint checkpoints/final_model.pt \
           --output-dir dist \
           --formats safetensors pytorch checksums \
           --device cuda

# Verify downloads
sha256sum -c dist/checksums/SHA256SUMS
```

**Security note:** Safetensors contains no executable code — it cannot trigger arbitrary
code execution on load (unlike PyTorch `.pt`/`.pth` which uses pickle). Always verify
SHA-256 checksums after downloading model files.

---

## Data Pipeline

ACI Next includes a complete data pipeline:

- **Downloader**: Curated Hugging Face datasets per curriculum stage (commercial-use licenses only)
- **Adapters**: JSONL, JSON, CSV, Parquet format converters
- **Processor**: Deduplication, filtering, train/val/test splitting, sharding
- **Loader**: PyTorch DataLoaders with capability-weighted sampling

```bash
# Download datasets
aci-download --stage 1

# Training automatically processes downloaded datasets into TrainingRecord JSONL format
```

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/ tests/
isort src/ tests/

# Lint
flake8 src/ tests/

# Type check
mypy src/
```

---

## Project Structure

```
aci/
├── pyproject.toml          # Modern Python packaging config
├── setup.py                # Legacy setup script
├── requirements.txt        # Core dependencies
├── LICENSE                 # MIT License
├── README.md               # This file
├── soul.md                 # AI persona / system prompt
├── configs/
│   └── curriculum.json     # 5-stage curriculum configuration
├── data/
│   ├── manifests/          # Dataset manifests
│   ├── raw/                # Raw downloaded datasets (gitignored)
│   └── processed/          # Sharded JSONL output (gitignored)
├── tests/
│   ├── __init__.py
│   └── test_model.py       # Unit tests
├── checkpoints/            # Model checkpoints (gitignored)
├── dist/                   # Distribution artifacts (gitignored)
└── src/aci/
    ├── __init__.py         # Package exports
    ├── __main__.py         # python -m aci entry point
    ├── model/
    │   ├── __init__.py
    │   ├── config.py       # ACIConfig, presets
    │   ├── transformer.py  # Transformer backbone (RoPE, RMSNorm, SwiGLU, GQA)
    │   ├── modules.py      # 6 cognitive modules
    │   └── model.py        # Main ACIModel (integrated cognitive LLM)
    ├── cli/
    │   ├── __init__.py
    │   ├── __main__.py     # python -m aci entry point
    │   ├── train.py        # Curriculum training CLI
    │   ├── infer.py        # Inference CLI
    │   ├── download.py     # Dataset downloader CLI
    │   └── export.py       # Model export CLI
    ├── data/
    │   ├── __init__.py
    │   ├── schema.py       # TrainingRecord, TaskType, Modality
    │   ├── adapters.py     # Dataset format adapters (JSONL/JSON/CSV/Parquet)
    │   ├── processor.py    # DataProcessor, ShardedJSONLWriter
    │   ├── loader.py       # UnifiedTrainingDataset, DataLoaders
    │   ├── manifest.py     # ManifestManager
    │   ├── curriculum.py   # CurriculumStage, CurriculumConfig
    │   └── downloader.py   # Hugging Face dataset downloader
    ├── training/
    │   ├── __init__.py
    │   ├── trainer.py      # ACITrainer (mixed precision, gradient accumulation, DDP)
    │   ├── curriculum.py   # CurriculumTrainer (5-stage ordered training)
    │   └── utils.py        # Optimizers, schedulers, checkpointing, utilities
    └── export/
        ├── __init__.py
        ├── safetensors_export.py  # Safetensors export (secure, no pickle)
        └── checksums.py    # SHA-256 integrity verification
```

---

## License

**Code**: MIT License — see [LICENSE](LICENSE)

**Datasets**: Each dataset retains its original license. The MIT license for this
codebase does NOT apply to third-party datasets. All datasets used are commercially
usable (Apache-2.0, MIT, CC0, CC-BY-4.0). No NC or SA licensed datasets are included.

| License | Datasets | Commercial Use |
|---------|----------|----------------|
| Apache-2.0 | GOEMOTIONS, ARC, UltraChat, OASST1, CodeAlpaca, Platypus, WizardLM, Evol-Instruct, NarrativeQA | ✅ |
| MIT | GSM8K, BigFive Personalities | ✅ |
| CC0 | BIG5, 16PF | ✅ |
| CC-BY-4.0 | Personality Reddit | ✅ (attribution) |
| CC-BY-SA-3.0 | (none — Dolly removed) | ⚠️ ShareAlike |
| CC-BY-NC-4.0 | (none — Alpaca removed) | ❌ Non-commercial |

---

## Citation

```bibtex
@software{aci,
  title = {ACI Next: Artificial Cognitive Intelligence Next Generation},
  author = {ACI Team},
  year = {2026},
  url = {https://github.com/aci/aci}
}
```

---

## Support

- **Issues**: [GitHub Issues](https://github.com/notsayedarman/aci/issues)
- **Discussions**: [GitHub Discussions](https://github.com/notsayedarman/aci/discussions)
- **Documentation**: This README
