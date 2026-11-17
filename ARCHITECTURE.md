# ACI Next Architecture

This document provides a deep dive into the ACI Next architecture, including
design decisions, module interactions, data flow, and training pipeline.

## Table of Contents

- [Overview](#overview)
- [High-Level Architecture](#high-level-architecture)
- [Transformer Backbone](#transformer-backbone)
- [Cognitive Modules](#cognitive-modules)
  - [Working Memory](#working-memory)
  - [Persistent Memory](#persistent-memory)
  - [Reasoning Module](#reasoning-module)
  - [Planning Module](#planning-module)
  - [Metacognition Module](#metacognition-module)
  - [Generation Module](#generation-module)
- [Data Flow](#data-flow)
- [Curriculum Training](#curriculum-training)
- [Training Pipeline](#training-pipeline)
- [Model Distribution](#model-distribution)
- [Design Decisions](#design-decisions)

## Overview

ACI Next is a research-grade cognitive architecture language model. Unlike
traditional LLM agents that use external tools, skills registries, or agent
harnesses, ACI Next integrates all cognitive capabilities directly into the
transformer forward pass as neural subnetworks.

Key design principles:

- **Integrated, not external**: All cognitive modules are neural networks inside the forward pass. No external agent loop, no tool harness, no skills registry.
- **JSON-native output**: Every model response is a valid JSON object conforming to a strict output contract.
- **Curriculum learning**: Training follows 5 ordered stages, from simple 1–5 line comprehension to integrated autonomy.
- **Secure distribution**: Safetensors format (no pickle deserialization vulnerability).
- **Commercially usable datasets only**: No NC (non-commercial) or SA (share-alike) licensed datasets.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Input Tokens                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Transformer Backbone                         │
│  (RoPE, RMSNorm, SwiGLU, GQA, Flash Attention 2)                │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Working      │  │ Persistent   │  │ Last Hidden  │
    │ Memory       │  │ Memory       │  │ State        │
    └──────────────┘  └──────────────┘  └──────────────┘
              │               │               │
              └───────────────┴───────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   Reasoning     │
                    │   (ACT halt)    │
                    └─────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        ┌────────────┐  ┌────────────┐  ┌────────────┐
        │ Planning   │  │ Metacognition│ Generation   │
        │            │  │             │              │
        └────────────┘  └────────────┘  └────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   JSON Output   │
                    │   Contract      │
                    └─────────────────┘
```

## Transformer Backbone

The backbone is a standard decoder-only Transformer with the following components:

| Component | Description |
|-----------|-------------|
| **RoPE** | Rotary Position Embeddings with optional NTK/linear scaling |
| **RMSNorm** | Root Mean Square Layer Normalization (more stable than LayerNorm) |
| **SwiGLU** | Gated linear unit activation (SiLU(x) * V(x)) |
| **GQA** | Grouped Query Attention (reduces KV cache memory) |
| **Flash Attention 2** | Memory-efficient attention (CUDA only) |
| **Gradient Checkpointing** | Trades compute for memory during training |

### Positional Embeddings

RoPE is used instead of learned absolute position embeddings because it:
- Generalizes better to longer sequences
- Has better extrapolation properties
- Is rotationally equivariant

### Attention Mask

The causal mask prevents attention to future tokens, enforcing the autoregressive property. Padding positions are masked with -10000.0 (effectively -infinity in softmax).

## Cognitive Modules

### Working Memory

**Purpose**: Bounded, recency-ordered buffer with attention-based read/write. Holds the most recent information for immediate access.

**Implementation**:
- `write_proj`: Projects hidden states to memory dimension
- `read_proj`: Projects memory read output back to hidden dimension
- `query_proj`: Projects query for attention-based reading
- `read_attention`: MultiheadAttention over memory slots
- `gate`: Sigmoid-gated write/update mechanism

**Why gated writes?** The gate controls how much new information overwrites existing memory, preventing catastrophic forgetting of important context.

**Why attention-based reading?** Allows the model to selectively attend to relevant memory slots rather than averaging all slots equally.

### Persistent Memory

**Purpose**: Large associative key-value store with cosine-similarity retrieval. Stores long-term information across the sequence.

**Implementation**:
- `keys`, `values`, `usage`: Buffer registers (non-persistent, per-rank in DDP)
- `query_proj`, `key_proj`, `value_proj`, `output_proj`: Linear projections
- `temperature`: Learnable temperature parameter for similarity scaling

**Why cosine similarity?** Provides scale-invariant similarity measurement, robust to magnitude differences in key vectors.

**Why top-k retrieval?** Retrieving only the top-k most similar keys is more efficient than attending to all memory slots, and reduces noise from irrelevant memories.

**Why non-persistent buffers in DDP?** Each TPU/GPU rank should maintain its own independent persistent memory. Synchronizing buffers across ranks would cause all ranks to share the same memory, defeating the purpose of independent memory per process.

### Reasoning Module

**Purpose**: Multi-step iterative attention over memory with Adaptive Computation Time (ACT) halting.

**Implementation**:
- `step_proj`: Per-step linear projections
- `memory_attention`: MultiheadAttention over combined working + persistent memory
- `combine`: Projects concatenated current + attended states
- `halt_head`: Sigmoid output for halting probability at each step

**Why ACT halting?** Allows the model to spend more reasoning steps on complex inputs and fewer on simple ones, improving compute efficiency.

**Why iterative attention?** Each reasoning step refines the representation by attending to memory, enabling multi-hop reasoning without external tool calls.

### Planning Module

**Purpose**: Autoregressive action planning with value estimation.

**Implementation**:
- `state_encoder`: Encodes current hidden state
- `action_embedding`: Embedding for discrete actions
- `planner_layers`: Small Transformer for planning
- `action_head`: Projects to action logits
- `value_head`: Projects to scalar value estimates

**Why autoregressive planning?** Actions are sequential — each action depends on previous actions. Autoregressive generation models this dependency naturally.

**Why value estimation?** Provides a learned value function for each action sequence, enabling better action selection during inference.

### Metacognition Module

**Purpose**: Confidence calibration, uncertainty estimation, error detection, strategy selection.

**Implementation**:
- `confidence_head`: Sigmoid output for confidence (0–1)
- `uncertainty_head`: Softplus output for uncertainty (0–∞)
- `error_detector`: Sigmoid output for error probability
- `strategy_selector`: Linear layer for strategy selection (4 strategies)
- `calibration_loss`: MSE between confidence and accuracy

**Why separate confidence and uncertainty?** Confidence measures "how sure am I about this answer?" Uncertainty measures "how much do I not know?" They are orthogonal — you can be confidently wrong or uncertain but correct.

**Why calibration loss?** Trains confidence to match actual accuracy, preventing overconfidence.

### Generation Module

**Purpose**: Hypothesis generation with novelty scoring.

**Implementation**:
- `concept_encoder`: Encodes current state into concept space
- `combination_layer`: MultiheadAttention for combining concepts
- `hypothesis_head`: Projects to vocabulary logits
- `novelty_scorer`: Scores how novel a hypothesis is

**Why novelty scoring?** Prevents the model from always generating the most probable (and often bland) response. Encourages exploration of alternative hypotheses.

## Data Flow

```
Input Tokens
    │
    ▼
[Embedding Layer]
    │
    ▼
[Transformer Layers × N]
    │
    ▼
[Hidden States: B × L × H]
    │
    ├──────────────┬──────────────┬──────────────┐
    │              │              │              │
[Working Memory] [Persistent Memory] [Last Hidden State]
    │              │              │
    └──────────────┴──────────────┴──────────────┘
                │
        [Reasoning Module: ACT halting]
                │
    ┌───────────┴───────────┬───────────┐
    │                       │           │
[Planning Module]    [Metacognition]  [Generation]
    │                       │           │
    └───────────┬───────────┴───────────┘
                │
    [JSON Output Contract]
                │
    [thought, reasoning_trace, confidence, ...]
```

## Curriculum Training

Training follows 5 ordered stages. Stages must be run in sequence — each stage builds on the previous one.

| Stage | Name | Focus | Steps | Cognitive Focus |
|-------|------|-------|-------|-----------------|
| 1 | Micro comprehension | 1–5 line syntax, grammar, simple QA | 25,000 | Information processing, working memory |
| 2 | Structure understanding | Paragraphs, documents, code files | 50,000 | Document QA, code comprehension |
| 3 | Combined reasoning | Math, logic, science, code | 75,000 | Reasoning, planning, generation |
| 4 | Cognitive integration | Memory, planning, metacognition | 50,000 | Metacognition, memory, planning |
| 5 | Integrated autonomy | Self-directed reasoning, self-correction | 50,000 | Planning, metacognition, autonomous inference |

**Why ordered stages?** Simple concepts must be mastered before complex ones. Stage 1 teaches the model basic syntax; stage 5 requires the model to use all cognitive modules together for self-directed reasoning.

**Why replay previous stage data?** A small ratio (10%) of previous stage data is replayed during each stage to prevent catastrophic forgetting.

## Training Pipeline

### Configuration

Training is configured via `ACIConfig` and `TrainingConfig`:

- `ACIConfig`: Model architecture, cognitive module sizes, curriculum stage, VRAM tier
- `TrainingConfig`: Training hyperparameters (learning rate, batch size, steps, mixed precision, DDP)

### Training Loop

1. **Forward pass**: Input tokens → Transformer → Cognitive modules → Logits + losses
2. **Loss computation**: Main LM loss + cognitive losses (planning, metacognition, generation, halt)
3. **Backward pass**: Gradient computation with gradient accumulation
4. **Optimizer step**: AdamW with weight decay separation (no decay on bias/norm/embedding)
5. **Scheduler step**: Cosine learning rate schedule with warmup

### Mixed Precision

- **BF16**: Preferred for training (no gradient scaling needed, stable on Ampere+)
- **FP16**: Requires gradient scaling (`GradScaler`) to prevent underflow
- **TF32**: Enabled on Ampere+ GPUs for faster matrix multiplication

### Distributed Data Parallel (DDP)

- Each process is assigned one GPU via `CUDA_VISIBLE_DEVICES`
- `torchrun --nproc_per_node=N` launches N processes
- Only rank 0 logs metrics and saves checkpoints
- Non-main processes still evaluate for gradient synchronization

## Model Distribution

ACI Next uses Safetensors as the primary distribution format:

| Format | Purpose |
|--------|---------|
| Safetensors | Universal distribution (recommended, secure, no pickle) |
| PyTorch (.bin) | Training/fine-tuning checkpoints |
| SHA-256 Checksums | Integrity verification |

**Why Safetensors?** Unlike PyTorch `.pt`/`.pth` files which use pickle (arbitrary code execution on load), Safetensors contains no executable code and uses memory-mapped loading for fast startup.

## Design Decisions

### Why No External Agent/Harness?

External agents introduce latency, complexity, and failure points. By integrating all cognitive capabilities into the forward pass, ACI Next:
- Reduces latency (single forward pass)
- Eliminates external dependencies
- Enables end-to-end gradient-based training
- Simplifies deployment

### Why JSON Output Contract?

Structured output enables:
- Programmatic parsing without regex
- Downstream application integration
- Self-describing responses (confidence, uncertainty, halt signal)
- Consistent interface across models

### Why Curriculum Learning?

Randomly mixed data causes the model to struggle with complex concepts before mastering basics. Curriculum learning:
- Accelerates convergence
- Improves final performance
- Reduces catastrophic forgetting

### Why No NC/SA Licensed Datasets?

NC (non-commercial) and SA (share-alike) licenses restrict commercial use. ACI Next is MIT-licensed and intended for commercial use, so only commercially usable datasets (Apache-2.0, MIT, CC0, CC-BY) are included.

## Project Structure

```
src/aci/
├── model/
│   ├── config.py       # ACIConfig, presets, TPU detection
│   ├── transformer.py  # Transformer backbone
│   ├── modules.py      # 6 cognitive modules
│   └── model.py        # Main ACIModel (integrated cognitive LLM)
├── cli/
│   ├── train.py        # Curriculum training CLI
│   ├── infer.py        # Inference CLI
│   ├── download.py     # Dataset downloader CLI
│   └── export.py       # Model export CLI
├── data/
│   ├── schema.py       # TrainingRecord, TaskType, Modality
│   ├── adapters.py     # Dataset format adapters
│   ├── processor.py    # Data processing pipeline
│   ├── loader.py       # DataLoaders with DDP sharding
│   ├── manifest.py     # Manifest management
│   ├── curriculum.py   # Curriculum stage configuration
│   └── downloader.py   # Hugging Face dataset downloader
├── training/
│   ├── trainer.py      # ACITrainer (mixed precision, DDP, checkpointing)
│   ├── curriculum.py   # CurriculumTrainer (5-stage training)
│   └── utils.py        # Optimizers, schedulers, checkpointing utilities
└── export/
    ├── safetensors_export.py  # Safetensors export
    └── checksums.py    # SHA-256 integrity verification
```
