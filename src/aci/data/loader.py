"""
Unified dataset loader for training.
Provides PyTorch-compatible DataLoaders with capability-weighted sampling.
"""
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Union
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, IterableDataset, DataLoader
from transformers import PreTrainedTokenizerBase

from .schema import TrainingRecord, TaskType, Modality, RecordMetadata


def _get_dist_info() -> tuple[int, int]:
    """Get distributed training info (rank, world_size)."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


@dataclass
class DataConfig:
    """Configuration for data loading."""
    data_dir: Path = Path("aci/data/processed")
    train_files: List[str] = field(default_factory=lambda: ["train-*.jsonl"])
    val_files: List[str] = field(default_factory=lambda: ["val-*.jsonl"])
    test_files: List[str] = field(default_factory=lambda: ["test-*.jsonl"])
    
    max_seq_length: int = 2048
    batch_size: int = 4
    num_workers: int = 2
    pin_memory: bool = False
    prefetch_factor: int = 2
    
    # Capability-weighted sampling
    capability_weights: Optional[Dict[str, float]] = None
    
    # Streaming
    streaming: bool = True
    buffer_size: int = 10000
    seed: int = 42


class UnifiedTrainingDataset(IterableDataset):
    """
    Streaming dataset for unified training data.
    Supports capability-weighted sampling and efficient tokenization.
    Properly shards data across DDP ranks and data loader workers.
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        data_dir: Union[str, Path],
        file_pattern: str = "train-*.jsonl",
        max_seq_length: int = 2048,
        capability_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
        buffer_size: int = 10000,
    ):
        self.tokenizer = tokenizer
        self.data_dir = Path(data_dir)
        self.file_pattern = file_pattern
        self.max_seq_length = max_seq_length
        self.capability_weights = capability_weights or {}
        self.seed = seed
        self.buffer_size = buffer_size
        
        # Find files
        self.files = sorted(self.data_dir.glob(file_pattern))
        if not self.files:
            raise FileNotFoundError(f"No files matching {file_pattern} in {data_dir}")
        
        # Build file index for weighted sampling
        self._file_index = self._build_file_index()
    
    def _build_file_index(self) -> List[Dict[str, Any]]:
        """Build index of files with capability info for weighted sampling."""
        index = []
        for file_path in self.files:
            # Quick scan to get capability distribution
            caps = defaultdict(int)
            count = 0
            try:
                with open(file_path, 'r') as f:
                    for line in f:
                        if count >= 1000:  # Sample first 1000 lines
                            break
                        try:
                            record = json.loads(line)
                            cap = record.get("metadata", {}).get("additional", {}).get("capability", "unknown")
                            caps[cap] += 1
                            count += 1
                        except:
                            pass
            except:
                pass
            
            index.append({
                "path": file_path,
                "capabilities": dict(caps),
                "sample_count": count,
            })
        
        return index
    
    def _select_file(self, rng: random.Random) -> Path:
        """Select a file based on capability weights using provided RNG."""
        if not self.capability_weights:
            return rng.choice(self.files)
        
        # Weight files by capability match
        weights = []
        for idx in self._file_index:
            weight = 1.0
            for cap, count in idx["capabilities"].items():
                weight *= self.capability_weights.get(cap, 1.0) ** (count / max(1, idx["sample_count"]))
            weights.append(max(weight, 0.01))
        
        return rng.choices(self.files, weights=weights)[0]
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        # Get worker info for data loader worker sharding
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1
        
        # Get DDP rank info for multi-GPU sharding
        rank, world_size = _get_dist_info()
        
        # Create a per-worker, per-rank RNG for deterministic but different data
        # Combine seed with rank and worker_id for unique streams
        combined_seed = self.seed + rank * 1000 + worker_id * 100
        rng = random.Random(combined_seed)
        
        buffer = []
        
        while True:
            # Select file using the rank/worker-specific RNG
            file_path = self._select_file(rng)
            
            # Read and buffer
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_idx, line in enumerate(f):
                    # Shard lines across ranks and workers
                    if (line_idx % world_size) != rank:
                        continue
                    if (line_idx // world_size) % num_workers != worker_id:
                        continue
                    
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        record_data = json.loads(line)
                        record = self._parse_record(record_data)
                        if record is None:
                            continue
                        
                        # Tokenize
                        encoding = self._tokenize_record(record)
                        if encoding is None:
                            continue
                        
                        buffer.append(encoding)
                        
                        # Yield from buffer
                        if len(buffer) >= self.buffer_size:
                            yield rng.choice(buffer)
                            buffer.pop(rng.randrange(len(buffer)))
                            
                    except Exception:
                        continue
            
            # Yield remaining buffer
            while buffer:
                yield rng.choice(buffer)
                buffer.pop(rng.randrange(len(buffer)))
    
    def _parse_record(self, data: Dict[str, Any]) -> Optional[TrainingRecord]:
        """Parse raw JSON to TrainingRecord."""
        try:
            from .schema import TrainingRecord, RecordMetadata, TaskType, Modality, Split
            
            # Handle both old and new schema
            if "id" in data:
                # New schema
                record = TrainingRecord.from_dict(data)
            else:
                # Old schema: {text, capability, source}
                record = TrainingRecord(
                    id="",
                    source=data.get("source", "unknown"),
                    task=TaskType(data.get("capability", "instruction_following")),
                    modality=[Modality.TEXT],
                    input=data.get("text", ""),
                    metadata=RecordMetadata(
                        license="unknown",
                        dataset_name=data.get("source", "unknown"),
                    ),
                )
            
            if not record.is_valid():
                return None
            
            return record
        except Exception:
            return None
    
    def _tokenize_record(self, record: TrainingRecord) -> Optional[Dict[str, torch.Tensor]]:
        """Tokenize a record for training."""
        text = record.get_text_for_training()
        if not text or len(text.strip()) < 10:
            return None
        
        try:
            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_seq_length,
                padding="max_length",
                return_tensors="pt",
            )
            
            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "task": record.task.value,
                "source": record.source,
            }
        except Exception:
            return None


class ShardedDataset(IterableDataset):
    """
    Dataset that reads from pre-sharded JSONL files.
    More efficient for large-scale training.
    Properly shards data across DDP ranks and data loader workers.
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        data_dir: Union[str, Path],
        split: str = "train",
        max_seq_length: int = 2048,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_seq_length = max_seq_length
        self.seed = seed
        
        # Find shard files
        pattern = f"train-{split}-*.jsonl"
        self.files = sorted(self.data_dir.glob(pattern))
        if not self.files:
            # Fallback to single file
            fallback = self.data_dir / f"{split}.jsonl"
            if fallback.exists():
                self.files = [fallback]
        
        if not self.files:
            raise FileNotFoundError(f"No files for split {split} in {data_dir}")
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        # Get worker info for data loader worker sharding
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1
        
        # Get DDP rank info for multi-GPU sharding
        rank, world_size = _get_dist_info()
        
        # Create a per-worker, per-rank RNG for deterministic but different data
        combined_seed = self.seed + rank * 1000 + worker_id * 100
        rng = random.Random(combined_seed)
        
        # Shard files across ranks
        rank_files = self.files[rank::world_size]
        
        for file_path in rank_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_idx, line in enumerate(f):
                    # Further shard lines across workers
                    if line_idx % num_workers != worker_id:
                        continue
                    
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        record_data = json.loads(line)
                        text = record_data.get("text", "")
                        
                        if not text or len(text.strip()) < 10:
                            continue
                        
                        encoding = self.tokenizer(
                            text,
                            truncation=True,
                            max_length=self.max_seq_length,
                            padding="max_length",
                            return_tensors="pt",
                        )
                        
                        input_ids = encoding["input_ids"].squeeze(0)
                        attention_mask = encoding["attention_mask"].squeeze(0)
                        labels = input_ids.clone()
                        labels[attention_mask == 0] = -100
                        
                        yield {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "labels": labels,
                        }
                    except Exception:
                        continue


def create_dataloader(
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
    split: str = "train",
) -> DataLoader:
    """Create a DataLoader for the specified split."""
    
    if split == "train":
        dataset = UnifiedTrainingDataset(
            tokenizer=tokenizer,
            data_dir=config.data_dir,
            file_pattern=config.train_files[0] if config.train_files else "train-*.jsonl",
            max_seq_length=config.max_seq_length,
            capability_weights=config.capability_weights,
            seed=config.seed,
            buffer_size=config.buffer_size,
        )
        shuffle = False  # IterableDataset handles shuffling
    else:
        dataset = ShardedDataset(
            tokenizer=tokenizer,
            data_dir=config.data_dir,
            split=split,
            max_seq_length=config.max_seq_length,
            seed=config.seed,
        )
        shuffle = False
    
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
        shuffle=shuffle,
        drop_last=(split == "train"),
    )


def create_all_dataloaders(
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
) -> Dict[str, DataLoader]:
    """Create train, validation, and test dataloaders."""
    return {
        "train": create_dataloader(tokenizer, config, "train"),
        "val": create_dataloader(tokenizer, config, "val"),
        "test": create_dataloader(tokenizer, config, "test"),
    }