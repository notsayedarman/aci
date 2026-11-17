"""
ACI Next - Unified Data Processing System
"""
from .schema import TrainingRecord, RecordMetadata, Modality, TaskType
from .adapters import DatasetAdapter, AdapterRegistry, get_adapter
from .loader import UnifiedTrainingDataset, create_dataloader, create_all_dataloaders, DataConfig
from .processor import DataProcessor, ProcessingConfig
from .manifest import ManifestManager
from .curriculum import CurriculumStage, CurriculumConfig, create_curriculum_schedule

__all__ = [
    "TrainingRecord",
    "RecordMetadata",
    "Modality",
    "TaskType",
    "DatasetAdapter",
    "AdapterRegistry",
    "get_adapter",
    "UnifiedTrainingDataset",
    "create_dataloader",
    "create_all_dataloaders",
    "DataConfig",
    "DataProcessor",
    "ProcessingConfig",
    "ManifestManager",
    "CurriculumStage",
    "CurriculumConfig",
    "create_curriculum_schedule",
]
