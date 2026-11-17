"""
Curriculum trainer for ACI Next v2.

Trains through 5 stages in order:
1. Micro comprehension (1-5 lines)
2. Structure understanding
3. Combined reasoning
4. Cognitive integration
5. Integrated autonomy

Each stage downloads its datasets, converts them to the TrainingRecord JSONL
format, and trains the model with the appropriate cognitive focus before advancing.
"""
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
from torch.utils.data import DataLoader

from ..model import ACIModel, ACIConfig, get_config
from ..data.curriculum import CurriculumConfig, create_curriculum_schedule
from ..data.downloader import download_stage_datasets
from ..data.loader import DataConfig, create_all_dataloaders
from ..data.schema import (
    TrainingRecord, RecordMetadata, TaskType, Modality,
    create_instruction_record, create_qa_record, create_reasoning_record,
)
from .trainer import ACITrainer, TrainingConfig
from transformers import AutoTokenizer


def _hf_record_to_training_record(
    record: Dict[str, Any],
    stage: int,
    capability: str,
    task: str,
    source: str,
) -> TrainingRecord:
    """Convert a raw HF dataset record into a TrainingRecord."""
    text = record.get("text") or record.get("input") or record.get("question", "")
    target = record.get("target") or record.get("output") or record.get("answer", "")

    if task == "math_reasoning":
        return create_reasoning_record(
            problem=text,
            solution=target,
            source=source,
            task=TaskType.MATHEMATICAL_REASONING,
            metadata=RecordMetadata(
                license="MIT",
                dataset_name=source,
                additional={"capability": capability, "stage": stage},
            ),
        )
    if task in ("multiple_choice", "science_reasoning"):
        return create_qa_record(
            question=text,
            answer=target,
            source=source,
            task=TaskType.REASONING,
            metadata=RecordMetadata(
                license="Apache-2.0",
                dataset_name=source,
                additional={"capability": capability, "stage": stage},
            ),
        )
    if task in ("function_calling", "tool_use"):
        return create_instruction_record(
            instruction=text,
            output=target,
            source=source,
            task=TaskType.TOOL_USE,
            metadata=RecordMetadata(
                license="Apache-2.0",
                dataset_name=source,
                additional={"capability": capability, "stage": stage},
            ),
        )
    if task == "memory_qa":
        return create_qa_record(
            question=text,
            answer=target,
            source=source,
            task=TaskType.READING_COMPREHENSION,
            metadata=RecordMetadata(
                license="Apache-2.0",
                dataset_name=source,
                additional={"capability": capability, "stage": stage},
            ),
        )
    # Default: instruction following
    return create_instruction_record(
        instruction=text,
        output=target,
        source=source,
        task=TaskType.INSTRUCTION_FOLLOWING,
        metadata=RecordMetadata(
            license="unknown",
            dataset_name=source,
            additional={"capability": capability, "stage": stage},
        ),
    )


def _convert_downloaded_file(
    input_path: Path,
    output_path: Path,
    stage: int,
    capability: str,
    task: str,
    source: str,
) -> int:
    """Convert a downloaded JSONL file to TrainingRecord JSONL."""
    count = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                # Strip our internal metadata if present
                raw.pop("_capability", None)
                raw.pop("_stage", None)
                raw.pop("_task", None)
                raw.pop("_source", None)
                rec = _hf_record_to_training_record(
                    raw, stage, capability, task, source
                )
                fout.write(rec.to_json() + "\n")
                count += 1
            except Exception:
                continue
    return count


class CurriculumTrainer:
    """
    Orchestrates curriculum training across 5 stages.
    """

    def __init__(
        self,
        model: ACIModel,
        config: ACIConfig,
        curriculum_path: str = "configs/curriculum.json",
        data_dir: str = "datasets",
        output_dir: str = "checkpoints",
        tokenizer_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Tokenizer
        tok_name = tokenizer_name or config.tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tok_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config.vocab_size = self.tokenizer.vocab_size

        # Curriculum
        self.curriculum = create_curriculum_schedule(curriculum_path)

        # State
        self.current_stage = config.curriculum_stage
        self.completed_stages: List[int] = []
        self.stage_metrics: Dict[int, Dict[str, float]] = {}

    def run(self):
        """Run the full curriculum from the current stage through stage 5."""
        print("=" * 70)
        print("ACI Next v2 — Curriculum Training")
        print("=" * 70)

        for stage_num in range(self.current_stage, 6):
            self._run_stage(stage_num)

        print("\nCurriculum training complete. All 5 stages finished.")

    def _run_stage(self, stage_num: int):
        """Run a single curriculum stage."""
        stage_cfg = self.curriculum.get_stage(stage_num)
        if stage_cfg is None:
            print(f"No config for stage {stage_num}, skipping.")
            return

        print(f"\n{'=' * 70}")
        print(f"STAGE {stage_num}: {stage_cfg.name.upper()}")
        print(f"{'=' * 70}")
        print(stage_cfg.description)
        print(f"Cognitive focus: {stage_cfg.cognitive_focus}")
        print(f"JSON output required: {stage_cfg.json_output_required}")
        print(f"Steps: {stage_cfg.steps} | Batch: {stage_cfg.batch_size} | LR: {stage_cfg.learning_rate}")

        # Step 1: Download datasets for this stage
        print(f"\n[1/4] Downloading datasets for stage {stage_num}...")
        raw_files = self._download_stage_datasets(stage_num)

        # Step 2: Convert to TrainingRecord JSONL
        print(f"\n[2/4] Converting datasets to TrainingRecord format...")
        processed_dir = self._convert_stage_datasets(stage_num, raw_files, stage_cfg)

        # Step 3: Create dataloaders
        print(f"\n[3/4] Creating dataloaders...")
        loaders = self._create_dataloaders(processed_dir, stage_cfg)
        train_loader = loaders["train"]
        val_loader = loaders["val"]

        # Step 4: Train
        print(f"\n[4/4] Training stage {stage_num}...")
        metrics = self._train_stage(stage_cfg, train_loader, val_loader)

        self.stage_metrics[stage_num] = metrics
        self.completed_stages.append(stage_num)
        self.config.curriculum_stage = stage_num + 1
        self.save_curriculum_state()

        print(f"\nStage {stage_num} complete. Eval loss: {metrics.get('eval_loss', 'N/A'):.4f}")

    def _download_stage_datasets(self, stage_num: int) -> List[str]:
        """Download datasets for this stage if not already present."""
        from ..data.downloader import DATASET_SELECTION

        stage_key_map = {
            1: "stage_1_micro_comprehension",
            2: "stage_2_structure_understanding",
            3: "stage_3_combined_reasoning",
            4: "stage_4_cognitive_integration",
            5: "stage_5_integrated_autonomy",
        }
        key = stage_key_map[stage_num]
        stage_datasets = DATASET_SELECTION.get(key, [])

        raw_dir = Path("datasets/raw") / f"stage_{stage_num}"
        if raw_dir.exists() and any(raw_dir.iterdir()):
            print(f"  Datasets already present at {raw_dir}")
            return [str(f) for f in raw_dir.glob("*.jsonl")]

        return download_stage_datasets(
            stage_num,
            output_dir="datasets/raw",
            max_records_per_dataset=None,
        )

    def _convert_stage_datasets(
        self, stage_num: int, raw_files: List[str], stage_cfg
    ) -> str:
        """Convert raw HF JSONL to TrainingRecord JSONL with splits."""
        output_dir = Path("datasets/processed") / f"stage_{stage_num}"
        output_dir.mkdir(parents=True, exist_ok=True)

        from ..data.downloader import DATASET_SELECTION
        stage_key_map = {
            1: "stage_1_micro_comprehension",
            2: "stage_2_structure_understanding",
            3: "stage_3_combined_reasoning",
            4: "stage_4_cognitive_integration",
            5: "stage_5_integrated_autonomy",
        }
        key = stage_key_map[stage_num]
        stage_datasets = {ds["name"]: ds for ds in DATASET_SELECTION.get(key, [])}

        all_records: List[str] = []

        for raw_file in raw_files:
            raw_path = Path(raw_file)
            # Find matching dataset info by filename
            ds_info = None
            for name, info in stage_datasets.items():
                safe_name = name.replace("/", "__")
                if safe_name in raw_path.name:
                    ds_info = info
                    break

            if ds_info is None:
                # Use defaults
                capability = "information_processing"
                task = "instruction_following"
                source = raw_path.stem
            else:
                capability = ds_info["capability"]
                task = ds_info["task"]
                source = ds_info["name"]

            out_file = output_dir / f"{raw_path.stem}_converted.jsonl"
            count = _convert_downloaded_file(
                raw_path, out_file, stage_num, capability, task, source
            )
            print(f"  Converted {count} records from {raw_path.name}")

            # Collect all lines for splitting
            with open(out_file, "r", encoding="utf-8") as f:
                all_records.extend(f.readlines())

        # Shuffle and split
        import random
        random.seed(42)
        random.shuffle(all_records)

        n = len(all_records)
        n_train = int(n * 0.9)
        n_val = int(n * 0.08)

        splits = {
            "train": all_records[:n_train],
            "val": all_records[n_train:n_train + n_val],
            "test": all_records[n_train + n_val:],
        }

        for split_name, lines in splits.items():
            split_file = output_dir / f"train-{split_name}-00000.jsonl"
            with open(split_file, "w", encoding="utf-8") as f:
                f.writelines(lines)
            print(f"  Wrote {len(lines)} records to {split_file.name}")

        return str(output_dir)

    def _create_dataloaders(
        self, data_dir: str, stage_cfg
    ) -> Dict[str, DataLoader]:
        """Create train/val/test dataloaders for this stage."""
        data_config = DataConfig(
            data_dir=Path(data_dir),
            train_files=["train-train-*.jsonl"],
            val_files=["train-val-*.jsonl"],
            test_files=["train-test-*.jsonl"],
            max_seq_length=stage_cfg.max_sequence_length,
            batch_size=stage_cfg.batch_size,
            num_workers=self.config.num_workers,
            capability_weights=None,
        )
        return create_all_dataloaders(self.tokenizer, data_config)

    def _train_stage(
        self, stage_cfg, train_loader: DataLoader, val_loader: DataLoader
    ) -> Dict[str, float]:
        """Train the model for one curriculum stage."""
        train_config = TrainingConfig(
            model_config=self.config,
            data_config=None,
            max_steps=stage_cfg.steps,
            warmup_steps=max(100, stage_cfg.steps // 10),
            gradient_accumulation_steps=max(1, self.config.gradient_accumulation_steps),
            max_grad_norm=self.config.max_grad_norm,
            learning_rate=stage_cfg.learning_rate,
            weight_decay=self.config.weight_decay,
            bf16=self.config.bf16,
            fp16=self.config.fp16,
            logging_steps=self.config.logging_steps,
            eval_steps=self.config.eval_steps,
            save_steps=self.config.save_steps,
            output_dir=str(self.output_dir / f"stage_{stage_cfg.stage}"),
            ddp=self.config.ddp,
            local_rank=self.config.local_rank,
            gradient_checkpointing=self.config.gradient_checkpointing,
            channels_last=self.config.tf32,
            compile_model=False,
            use_wandb=False,
        )

        trainer = ACITrainer(
            model=self.model,
            config=train_config,
            train_dataloader=train_loader,
            eval_dataloader=val_loader,
        )

        trainer.train()

        eval_metrics = trainer.evaluate(val_loader)
        return eval_metrics

    def save_curriculum_state(self, path: str = "checkpoints/curriculum_state.json"):
        """Save progress so training can resume across stages."""
        state = {
            "current_stage": self.current_stage,
            "completed_stages": self.completed_stages,
            "stage_metrics": self.stage_metrics,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(state, f, indent=2)

    def load_curriculum_state(self, path: str = "checkpoints/curriculum_state.json"):
        """Load progress to resume."""
        if not Path(path).exists():
            return
        with open(path, "r") as f:
            state = json.load(f)
        self.current_stage = state.get("current_stage", 1)
        self.completed_stages = state.get("completed_stages", [])
        self.stage_metrics = state.get("stage_metrics", {})


def create_curriculum_trainer(
    model: ACIModel,
    config: Optional[ACIConfig] = None,
    curriculum_path: str = "configs/curriculum.json",
) -> CurriculumTrainer:
    if config is None:
        config = get_config()
    return CurriculumTrainer(
        model=model,
        config=config,
        curriculum_path=curriculum_path,
    )
