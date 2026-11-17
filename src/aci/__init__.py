"""
ACI Next v2 - Artificial Cognitive Intelligence Next Generation
A modular cognitive architecture with integrated curriculum learning.

Architecture:
- Transformer backbone with RoPE, RMSNorm, SwiGLU, GQA, Flash Attention 2
- 6 cognitive modules: Working Memory, Persistent Memory, Reasoning, Planning,
  Metacognition, Generation
- soul.md persona / system prompt integration
- JSON output contract on every generation
- Curriculum learning: 5 stages (micro comprehension -> integrated autonomy)
- GPU-optimized training for NVIDIA T4 and modern GPUs

Capabilities:
1. Information Processing & Representation
2. Memory & Knowledge
3. Learning & Adaptation
4. Reasoning & Inference
5. Generation, Exploration & Discovery
6. Planning & Decision-Making
7. Metacognition & Self-Control
"""

__version__ = "1.0.0"
__author__ = "ACI Next Team"
__license__ = "MIT"

from .model import ACIModel, ACIConfig, ACIOutput, get_config, get_t4_config, create_model
from .data import (
    TrainingRecord, RecordMetadata, TaskType, Modality,
    DataProcessor, ProcessingConfig, UnifiedTrainingDataset,
    create_all_dataloaders, DataConfig,
    CurriculumStage, CurriculumConfig, create_curriculum_schedule,
)
from .training import ACITrainer, TrainingConfig, CurriculumTrainer, create_trainer
from .export import export_safetensors, save_safetensors, file_sha256, generate_checksums, write_checksums

__all__ = [
    "ACIModel",
    "ACIConfig",
    "ACIOutput",
    "get_config",
    "get_t4_config",
    "create_model",
    "export_safetensors",
    "save_safetensors",
    "file_sha256",
    "generate_checksums",
    "write_checksums",
    "TrainingRecord",
    "RecordMetadata",
    "TaskType",
    "Modality",
    "DataProcessor",
    "ProcessingConfig",
    "UnifiedTrainingDataset",
    "create_all_dataloaders",
    "DataConfig",
    "CurriculumStage",
    "CurriculumConfig",
    "create_curriculum_schedule",
    "ACITrainer",
    "TrainingConfig",
    "CurriculumTrainer",
    "create_trainer",
]
