# API Reference

This document provides API reference documentation for the ACI Next Python package.

## Table of Contents

- [aci.model](#acimodel)
  - [ACIConfig](#aciconfig)
  - [ACIModel](#acimodel)
  - [ACIOutput](#acioutput)
  - [Presets](#presets)
- [aci.data](#acidata)
  - [TrainingRecord](#trainingrecord)
  - [RecordMetadata](#recordmetadata)
  - [TaskType](#tasktype)
  - [Modality](#modality)
  - [DatasetAdapter](#datasetadapter)
  - [AdapterRegistry](#adapterregistry)
  - [DataConfig](#dataconfig)
  - [UnifiedTrainingDataset](#unifiedtrainingdataset)
- [aci.training](#acitraining)
  - [TrainingConfig](#trainingconfig-1)
  - [ACITrainer](#acitrainer)
  - [CurriculumTrainer](#curriculumtrainer)
- [aci.export](#aciexport)
- [aci.cli](#acicli)

---

## aci.model

### ACIConfig

```python
from aci.model import ACIConfig, get_config

cfg = ACIConfig(
    vocab_size=32000,
    hidden_size=768,
    num_layers=12,
    num_heads=12,
    device="cuda",
    bf16=True,
    gradient_checkpointing=True,
)
```

Or use presets:

```python
cfg = get_config("tiny")   # ~3M params, 2GB VRAM
cfg = get_config("small")  # ~25M params, 6GB VRAM
cfg = get_config("base")   # ~125M params, 16GB VRAM
cfg = get_config("t4")     # T4-optimized, 16GB VRAM
cfg = get_config("huge")   # ~1B+ params, 128GB VRAM
```

#### Key Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vocab_size` | int | 32000 | Vocabulary size |
| `hidden_size` | int | 768 | Transformer hidden dimension |
| `num_layers` | int | 12 | Number of transformer layers |
| `num_heads` | int | 12 | Number of attention heads |
| `num_kv_heads` | int\|None | None | GQA KV heads (None = num_heads) |
| `intermediate_size` | int | 3072 | Feed-forward intermediate size |
| `max_position_embeddings` | int | 4096 | Max sequence length |
| `working_memory_slots` | int | 8 | Working memory buffer slots |
| `working_memory_dim` | int | 256 | Working memory dimension |
| `persistent_memory_size` | int | 2048 | Persistent memory entries |
| `persistent_memory_dim` | int | 256 | Persistent memory dimension |
| `reasoning_depth` | int | 4 | Reasoning iterations |
| `planning_horizon` | int | 8 | Planning steps ahead |
| `json_output` | bool | True | Force valid JSON output |
| `device` | str | "cuda" | cuda/cpu/tpu |
| `bf16` | bool | True | Use bfloat16 mixed precision |
| `fp16` | bool | False | Use float16 mixed precision |
| `gradient_checkpointing` | bool | True | Activation checkpointing |
| `vram_gb` | int | 16 | GPU VRAM tier |
| `curriculum_stage` | int | 1 | Current curriculum stage (1-5) |
| `curriculum_path` | str | "configs/curriculum.json" | Curriculum config path |

#### Methods

**`print_config()`** — Print all configuration values.

**`num_parameters`** (property) — Estimate total parameter count.

**`__post_init__()`** — Auto-loads `soul.md` and `curriculum.json` if present.

### ACIModel

```python
from aci.model import ACIModel
from transformers import AutoTokenizer

cfg = get_config("tiny")
cfg.device = "cpu"
cfg.json_output = True

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
cfg.vocab_size = tokenizer.vocab_size

model = ACIModel(cfg)
```

#### Methods

**`forward(input_ids, attention_mask=None, labels=None, working_memory=None, persistent_memory=None, past_key_values=None, use_cache=False, return_dict=True, planning_targets=None, reasoning_targets=None, metacognition_targets=None, generation_targets=None)`** — Integrated forward pass through transformer + all 6 cognitive modules. Returns `ACIOutput`.

**`think(prompt, tokenizer, max_new_tokens=200, temperature=0.7, top_k=50, top_p=0.95, eos_token_id=None)`** — Generate a JSON-structured response. Returns a dict with all 9 contract fields.

**`get_num_params()`** — Return total parameter count.

**`create_model(config=None)`** — Factory function: `model = create_model()` or `create_model(cfg)`.

### ACIOutput

Dataclass returned by `forward()`:

| Field | Type | Description |
|-------|------|-------------|
| `logits` | torch.Tensor | Output logits from JSON head |
| `loss` | torch.Tensor\|None | Combined loss (LM + cognitive) |
| `working_memory` | torch.Tensor\|None | Updated working memory state |
| `persistent_memory` | torch.Tensor\|None | Persistent memory output |
| `reasoning_halt` | torch.Tensor\|None | ACT halt probabilities |
| `planning_actions` | torch.Tensor\|None | Planning action logits |
| `planning_values` | torch.Tensor\|None | Planning value estimates |
| `planning_loss` | torch.Tensor\|None | Planning loss |
| `metacognition` | dict\|None | Confidence, uncertainty, error_prob |
| `generation` | dict\|None | Hypothesis logits, novelty scores |
| `past_key_values` | list\|None | Cached key/values for generation |
| `cognitive_losses` | dict\|None | Individual cognitive loss components |

### Presets

| Preset | Params | VRAM | Use Case |
|--------|--------|------|----------|
| `tiny` | ~3M | 2 GB | Testing, CI |
| `small` | ~25M | 6 GB | Development |
| `base` | ~125M | 16 GB | Production |
| `medium` | ~350M | 24 GB | Large scale |
| `large` | ~1B | 48 GB | Research |
| `huge` | ~1B+ | 128 GB | Maximum scale |
| `t4` | ~125M | 16 GB | T4 GPU |
| `moe_small` | ~25M | 8 GB | MoE testing |
| `moe_base` | ~125M | 24 GB | MoE production |
| `tpu_v2` | ~125M | TPU | TPU v2-8 |
| `tpu_v3` | ~350M | TPU | TPU v3-8 |
| `tpu_v4` | ~1B | TPU | TPU v4-4 |
| `tpu_v5e` | ~125M | TPU | TPU v5e |

**TPU detection:**

```python
from aci.model import has_tpu, get_tpu_devices

if has_tpu():
    devices = get_tpu_devices()
    print(f"TPU devices: {devices}")
```

---

## aci.data

### TrainingRecord

```python
from aci.data import TrainingRecord, RecordMetadata, TaskType, Modality

record = TrainingRecord(
    id="unique-id",
    source="my-dataset",
    task=TaskType.INSTRUCTION_FOLLOWING,
    modality=[Modality.TEXT],
    input="What is 2+2?",
    target="4",
    metadata=RecordMetadata(
        license="Apache-2.0",
        dataset_name="my-dataset",
    ),
)
```

#### Methods

- **`get_text_for_training()`** — Get text representation for LM training
- **`is_valid(min_length=10)`** — Check if record has sufficient content
- **`get_hash()`** — Get SHA-256 hash for deduplication
- **`to_json()` / `from_json(s)`** — Serialize/deserialize
- **`to_dict()` / `from_dict(d)`** — Convert to/from dict

### TaskType

```python
from aci.data import TaskType

TaskType.INSTRUCTION_FOLLOWING      # instruction_following
TaskType.CONVERSATION               # conversation
TaskType.REASONING                  # reasoning
TaskType.MATHEMATICAL_REASONING     # mathematical_reasoning
TaskType.CODE_GENERATION            # code_generation
TaskType.QUESTION_ANSWERING         # question_answering
TaskType.READING_COMPREHENSION      # reading_comprehension
TaskType.CLASSIFICATION             # classification
TaskType.MULTI_LABEL_CLASSIFICATION # multi_label_classification
TaskType.SUMMARIZATION              # summarization
TaskType.TRANSLATION                # translation
TaskType.PERSONALITY_PREDICTION     # personality_prediction
TaskType.EMOTION_CLASSIFICATION     # emotion_classification
TaskType.LONG_CONTEXT_QA            # long_context_qa
TaskType.TOOL_USE                   # tool_use
TaskType.PLANNING                   # planning
TaskType.RETRIEVAL                  # retrieval
```

### Modality

```python
from aci.data import Modality

Modality.TEXT      # text
Modality.IMAGE     # image
Modality.AUDIO     # audio
Modality.VIDEO     # video
Modality.STRUCTURED # structured
Modality.CODE      # code
```

### DatasetAdapter

Abstract base class for converting dataset formats to `TrainingRecord`.

```python
from aci.data import DatasetAdapter, JSONLAdapter

adapter = JSONLAdapter(
    source_name="my-dataset",
    license="Apache-2.0",
    task_type=TaskType.INSTRUCTION_FOLLOWING,
    record_transformer=my_transformer,
)

for record in adapter.iter_records(Path("data.jsonl")):
    print(record.get_text_for_training())
```

### AdapterRegistry

```python
from aci.data import get_registry

registry = get_registry()
adapter = registry.get("ultrachat")
names = registry.list_adapters()
```

### DataConfig

```python
from aci.data import DataConfig

config = DataConfig(
    data_dir=Path("datasets/processed"),
    train_files=["train-*.jsonl"],
    val_files=["train-val-*.jsonl"],
    max_seq_length=2048,
    batch_size=8,
    num_workers=4,
    capability_weights={"reasoning": 2.0, "memory": 1.0},
)
```

### UnifiedTrainingDataset

Streaming dataset with capability-weighted sampling and DDP-aware sharding. Used internally by `create_dataloader()`.

### create_dataloader / create_all_dataloaders

```python
from aci.data import create_dataloader, create_all_dataloaders

train_loader = create_dataloader(tokenizer, config, split="train")
all_loaders = create_all_dataloaders(tokenizer, config)
# Returns: {"train": ..., "val": ..., "test": ...}
```

---

## aci.training

### TrainingConfig

```python
from aci.training import TrainingConfig

config = TrainingConfig(
    model_config=aci_config,
    max_steps=100000,
    warmup_steps=1000,
    gradient_accumulation_steps=4,
    learning_rate=3e-4,
    weight_decay=0.1,
    bf16=True,
    gradient_checkpointing=True,
    output_dir="checkpoints",
    ddp=False,
    local_rank=-1,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_config` | ACIConfig | required | Model configuration |
| `data_config` | DataConfig | required | Data configuration |
| `max_steps` | int | 100000 | Max training steps |
| `warmup_steps` | int | 1000 | LR warmup steps |
| `gradient_accumulation_steps` | int | 4 | Gradient accumulation steps |
| `max_grad_norm` | float | 1.0 | Gradient clipping norm |
| `learning_rate` | float | 3e-4 | Learning rate |
| `weight_decay` | float | 0.1 | Weight decay |
| `bf16` | bool | True | Use bfloat16 |
| `fp16` | bool | False | Use float16 |
| `logging_steps` | int | 50 | Log every N steps |
| `eval_steps` | int | 2500 | Evaluate every N steps |
| `save_steps` | int | 5000 | Save every N steps |
| `output_dir` | str | "checkpoints" | Output directory |
| `ddp` | bool | False | Enable DDP |
| `local_rank` | int | -1 | Local rank for DDP |
| `gradient_checkpointing` | bool | True | Activation checkpointing |

### ACITrainer

```python
from aci.training import ACITrainer

trainer = ACITrainer(
    model=model,
    config=train_config,
    train_dataloader=train_loader,
    eval_dataloader=val_loader,
)

trainer.train()
metrics = trainer.evaluate(val_loader)
trainer.save_checkpoint("checkpoints/model.pt")
trainer.load_checkpoint("checkpoints/model.pt")
```

#### Methods

- **`train()`** — Main training loop with gradient accumulation, logging, eval, checkpointing
- **`evaluate(dataloader, num_batches=100)`** — Evaluate on validation data
- **`save_checkpoint(path, is_best=False)`** — Save model + optimizer + scheduler state
- **`load_checkpoint(path)`** — Load checkpoint (registers `ACIConfig` as safe global for PyTorch 2.6+)

### CurriculumTrainer

```python
from aci.training import CurriculumTrainer

trainer = CurriculumTrainer(
    model=model,
    config=aci_config,
    curriculum_path="configs/curriculum.json",
)

trainer.run()  # Trains stages 1→5 in order
```

### create_curriculum_trainer

```python
from aci.training import create_curriculum_trainer

trainer = create_curriculum_trainer(model, config)
```

---

## aci.export

```python
from aci.export import export_safetensors, generate_checksums

# Export to Safetensors
path = export_safetensors(
    model,
    "dist/safetensors/model.safetensors",
    metadata={"version": "1.0.0", "model_type": "aci"},
)

# Generate checksums
checksums = generate_checksums(
    "dist",
    "dist/checksums/SHA256SUMS",
)
```

| Function | Description |
|----------|-------------|
| `export_safetensors(model, output_path, metadata)` | Export model to Safetensors format |
| `save_safetensors(model, output_dir, filename, metadata)` | Convenience: save to default directory |
| `file_sha256(path)` | Compute SHA-256 hex digest of a file |
| `generate_checksums(directory, output_path, pattern)` | Generate checksums for all files in directory |
| `write_checksums(files, output_path, base_dir)` | Write checksums for specific files |

---

## aci.cli

Four CLI commands are installed as console scripts:

| Command | Description |
|---------|-------------|
| `aci-train` | Curriculum training |
| `aci-infer` | Inference |
| `aci-download` | Dataset downloader |
| `aci-export` | Model export |

### aci-train

```bash
aci-train --preset tiny --start-stage 1 --device cpu --steps 100
aci-train --preset t4 --device cuda --ddp
aci-train --config my_config.json
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--preset` | str | `t4` | Model preset |
| `--config` | str | None | Custom config JSON |
| `--curriculum` | str | `configs/curriculum.json` | Curriculum JSON |
| `--start-stage` | int | 1 | Starting stage (1-5) |
| `--device` | str | `cuda` | `cuda`, `cpu`, or `tpu` |
| `--tpu-cores` | int | None | TPU cores |
| `--tokenizer` | str | `gpt2` | Tokenizer name |
| `--steps` | int | None | Override max steps |
| `--ddp` | flag | false | Enable DDP |
| `--local-rank` | int | -1 | Local rank (auto-detected) |

### aci-infer

```bash
aci-infer --checkpoint checkpoints/stage_1/final_model.pt --prompt "Hello"
aci-infer --checkpoint checkpoints/stage_1/final_model.pt --interactive
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--checkpoint` | str | required | Path to checkpoint |
| `--prompt` | str | "Hello..." | Input prompt |
| `--max-new-tokens` | int | 200 | Max tokens |
| `--temperature` | float | 0.7 | Sampling temperature |
| `--top-k` | int | 50 | Top-k sampling |
| `--top-p` | float | 0.95 | Top-p sampling |
| `--device` | str | `cuda` | `cuda` or `cpu` |
| `--config` | str | None | Config JSON override |
| `--interactive` | flag | false | Interactive mode |

### aci-download

```bash
aci-download --stage 1 --max-records 1000
aci-download --list
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--stage` | int | None | Stage 1-5 |
| `--output-dir` | str | `datasets/raw` | Output directory |
| `--max-records` | int | None | Max records per dataset |
| `--list` | flag | false | List available datasets |

### aci-export

```bash
aci-export --preset tiny --output-dir dist --formats safetensors pytorch checksums
aci-export --checkpoint checkpoints/model.pt --output-dir dist --device cuda
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--checkpoint` | str | None | Path to checkpoint |
| `--preset` | str | `tiny` | Model preset |
| `--output-dir` | str | `dist` | Output directory |
| `--formats` | list | `safetensors pytorch checksums` | Export formats |
| `--device` | str | `cpu` | `cuda` or `cpu` |
