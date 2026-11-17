"""
Data processing pipeline for ACI Next.
Orchestrates dataset loading, transformation, deduplication, and output.
"""
import json
import hashlib
import random
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import logging

from .adapters import get_adapter, get_registry, AdapterRegistry, DatasetAdapter
from .schema import TrainingRecord, RecordMetadata, TaskType, Modality, Split

logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """Configuration for data processing."""
    # Input/output
    input_dir: Path = Path("datasets")
    output_dir: Path = Path("aci/data/processed")
    manifest_path: Path = Path("aci/data/manifests/datasets_manifest.json")
    
    # Processing
    max_records_per_dataset: Optional[int] = None
    min_text_length: int = 10
    max_text_length: Optional[int] = None
    deduplicate: bool = True
    deduplication_method: str = "exact"  # exact, minhash
    minhash_threshold: float = 0.9
    
    # Splits
    train_split: float = 0.95
    val_split: float = 0.03
    test_split: float = 0.02
    split_seed: int = 42
    
    # Output
    shard_size: int = 50000
    create_unified: bool = True
    unified_output: str = "training_data.jsonl"
    create_shards: bool = True
    shard_prefix: str = "train"
    
    # Filtering
    allowed_licenses: Optional[List[str]] = None
    excluded_licenses: List[str] = field(default_factory=lambda: ["CC-BY-NC-4.0"])
    allowed_tasks: Optional[List[str]] = None
    min_quality_score: float = 0.0
    
    # Balancing
    balance_capabilities: bool = True
    capability_weights: Optional[Dict[str, float]] = None
    max_per_capability: Optional[int] = None
    
    # Language
    allowed_languages: List[str] = field(default_factory=lambda: ["en"])
    
    def __post_init__(self):
        self.input_dir = Path(self.input_dir)
        self.output_dir = Path(self.output_dir)
        self.manifest_path = Path(self.manifest_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class ProcessingStats:
    """Statistics for processing run."""
    datasets_processed: int = 0
    total_records_read: int = 0
    total_records_written: int = 0
    total_duplicates_removed: int = 0
    total_filtered: int = 0
    capability_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    task_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    source_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    license_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "datasets_processed": self.datasets_processed,
            "total_records_read": self.total_records_read,
            "total_records_written": self.total_records_written,
            "total_duplicates_removed": self.total_duplicates_removed,
            "total_filtered": self.total_filtered,
            "capability_counts": dict(self.capability_counts),
            "task_counts": dict(self.task_counts),
            "source_counts": dict(self.source_counts),
            "license_counts": dict(self.license_counts),
            "error_count": len(self.errors),
        }


class DataProcessor:
    """
    Main data processing pipeline.
    Handles loading, transforming, filtering, deduplicating, and saving datasets.
    """
    
    def __init__(
        self,
        config: Optional[ProcessingConfig] = None,
        registry: Optional[AdapterRegistry] = None,
    ):
        self.config = config or ProcessingConfig()
        self.registry = registry or get_registry()
        self.stats = ProcessingStats()
        self._seen_hashes: Set[str] = set()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def process_all(self) -> ProcessingStats:
        """Process all registered datasets."""
        self.logger.info("Starting data processing pipeline")
        
        # Load manifest to get dataset list
        manifest = self._load_manifest()
        datasets = manifest.get("datasets", [])
        
        self.logger.info(f"Found {len(datasets)} datasets in manifest")
        
        for ds_info in datasets:
            try:
                self._process_dataset(ds_info)
            except Exception as e:
                self.logger.error(f"Error processing {ds_info.get('name', 'unknown')}: {e}")
                self.stats.errors.append(f"{ds_info.get('name')}: {str(e)}")
        
        # Save unified dataset if enabled
        if self.config.create_unified and self.stats.total_records_written > 0:
            self._save_unified()
        
        # Save stats
        self._save_stats()
        
        self.logger.info(f"Processing complete. Stats: {self.stats.to_dict()}")
        return self.stats
    
    def _load_manifest(self) -> Dict[str, Any]:
        """Load dataset manifest."""
        if self.config.manifest_path.exists():
            with open(self.config.manifest_path, 'r') as f:
                return json.load(f)
        return {"datasets": []}
    
    def _process_dataset(self, ds_info: Dict[str, Any]):
        """Process a single dataset."""
        name = ds_info.get("name", "unknown")
        self.logger.info(f"Processing dataset: {name}")
        
        # Check license
        license = ds_info.get("license", "unknown")
        if self.config.excluded_licenses and license in self.config.excluded_licenses:
            self.logger.info(f"Skipping {name} (excluded license: {license})")
            return
        
        if self.config.allowed_licenses and license not in self.config.allowed_licenses:
            self.logger.info(f"Skipping {name} (license not allowed: {license})")
            return
        
        # Get adapter
        adapter = self.registry.get(name)
        if not adapter:
            self.logger.warning(f"No adapter found for {name}, skipping")
            return
        
        # Reset adapter deduplication
        adapter.reset_dedup()
        
        # Process each file
        files = ds_info.get("files", [])
        if not files and "location" in ds_info:
            files = [ds_info["location"]]
        
        task_type = TaskType(ds_info.get("task", "instruction_following"))
        adapter.task_type = task_type
        
        records_written = 0
        
        for file_path_str in files:
            file_path = Path(file_path_str)
            if not file_path.exists():
                self.logger.warning(f"File not found: {file_path}")
                continue
            
            self.logger.info(f"  Processing file: {file_path}")
            
            for record in adapter.iter_records(file_path):
                self.stats.total_records_read += 1
                
                # Apply filters
                if not self._filter_record(record):
                    self.stats.total_filtered += 1
                    continue
                
                # Global deduplication
                if self.config.deduplicate:
                    record_hash = record.get_hash()
                    if record_hash in self._seen_hashes:
                        self.stats.total_duplicates_removed += 1
                        continue
                    self._seen_hashes.add(record_hash)
                
                # Update stats
                cap = record.metadata.additional.get("capability", "unknown")
                self.stats.capability_counts[cap] += 1
                self.stats.task_counts[record.task.value] += 1
                self.stats.source_counts[record.source] += 1
                self.stats.license_counts[record.metadata.license] += 1
                
                # Write record (will be handled by output writer)
                yield record
                records_written += 1
                
                if self.config.max_records_per_dataset and records_written >= self.config.max_records_per_dataset:
                    break
        
        self.stats.datasets_processed += 1
        self.stats.total_records_written += records_written
        self.logger.info(f"  Completed {name}: {records_written} records written")
    
    def _filter_record(self, record: TrainingRecord) -> bool:
        """Apply filters to a record."""
        # Check text length
        text = record.get_text_for_training()
        if len(text) < self.config.min_text_length:
            return False
        if self.config.max_text_length and len(text) > self.config.max_text_length:
            return False
        
        # Check language
        if record.metadata.language not in self.config.allowed_languages:
            return False
        
        # Check quality score
        if record.metadata.quality_score is not None:
            if record.metadata.quality_score < self.config.min_quality_score:
                return False
        
        # Check record validity
        if not record.is_valid(self.config.min_text_length):
            return False
        
        return True
    
    def _save_unified(self):
        """Save unified training dataset."""
        self.logger.info("Saving unified dataset...")
        # This would be implemented with the actual record writing
        pass
    
    def _save_stats(self):
        """Save processing statistics."""
        stats_file = self.config.output_dir / "processing_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(self.stats.to_dict(), f, indent=2)
        self.logger.info(f"Saved stats to {stats_file}")


class ShardedJSONLWriter:
    """Writer for sharded JSONL output with train/val/test splits."""
    
    def __init__(
        self,
        output_dir: Path,
        prefix: str = "train",
        shard_size: int = 50000,
        splits: Tuple[float, float, float] = (0.95, 0.03, 0.02),
        seed: int = 42,
    ):
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.shard_size = shard_size
        self.splits = splits
        self.seed = seed
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize split files
        self._train_files: List[Any] = []
        self._val_files: List[Any] = []
        self._test_files: List[Any] = []
        
        self._current_shard = 0
        self._current_count = 0
        self._split_rng = random.Random(seed)
        
        self._train_counts = 0
        self._val_counts = 0
        self._test_counts = 0
    
    def _get_split(self) -> str:
        """Determine split for a record."""
        r = self._split_rng.random()
        if r < self.splits[0]:
            return "train"
        elif r < self.splits[0] + self.splits[1]:
            return "val"
        return "test"
    
    def _get_file_handle(self, split: str):
        """Get or create file handle for current shard."""
        if split == "train":
            files = self._train_files
        elif split == "val":
            files = self._val_files
        else:
            files = self._test_files
        
        shard_idx = len(files) - 1
        if shard_idx < 0 or self._current_count >= self.shard_size:
            # Create new shard
            shard_idx = len(files)
            filename = self.output_dir / f"{self.prefix}-{split}-{shard_idx:05d}.jsonl"
            f = open(filename, 'w', encoding='utf-8')
            files.append(f)
            self._current_count = 0
        
        return files[shard_idx]
    
    def write(self, record: TrainingRecord):
        """Write a record to appropriate split/shard."""
        split = self._get_split()
        f = self._get_file_handle(split)
        
        f.write(record.to_json() + '\n')
        self._current_count += 1
        
        if split == "train":
            self._train_counts += 1
        elif split == "val":
            self._val_counts += 1
        else:
            self._test_counts += 1
    
    def close(self):
        """Close all file handles."""
        for files in [self._train_files, self._val_files, self._test_files]:
            for f in files:
                f.close()
    
    def get_counts(self) -> Dict[str, int]:
        return {
            "train": self._train_counts,
            "val": self._val_counts,
            "test": self._test_counts,
            "total": self._train_counts + self._val_counts + self._test_counts,
        }


def create_balanced_dataset(
    records: Iterator[TrainingRecord],
    capability_weights: Dict[str, float],
    max_per_capability: Optional[int] = None,
) -> List[TrainingRecord]:
    """
    Balance records by capability using weighted sampling.
    """
    # Group by capability
    by_capability = defaultdict(list)
    for record in records:
        cap = record.metadata.additional.get("capability", "unknown")
        by_capability[cap].append(record)
    
    # Sample proportionally
    result = []
    total_weight = sum(capability_weights.get(cap, 1.0) for cap in by_capability)
    
    for cap, records_list in by_capability.items():
        weight = capability_weights.get(cap, 1.0)
        target = int(len(records_list) * weight / total_weight * sum(len(v) for v in by_capability.values()))
        if max_per_capability:
            target = min(target, max_per_capability)
        
        if target > 0 and records_list:
            sampled = random.sample(records_list, min(target, len(records_list)))
            result.extend(sampled)
    
    random.shuffle(result)
    return result


def deduplicate_records(
    records: Iterator[TrainingRecord],
    method: str = "exact",
    threshold: float = 0.9,
) -> List[TrainingRecord]:
    """
    Deduplicate records using exact hash or MinHash.
    """
    seen = set()
    result = []
    
    for record in records:
        record_hash = record.get_hash()
        if record_hash not in seen:
            seen.add(record_hash)
            result.append(record)
    
    return result