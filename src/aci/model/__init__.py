"""
ACI Next v2 - Model Architecture
"""
from .config import ACIConfig, get_config, get_t4_config, has_tpu, get_tpu_devices
from .transformer import ACITransformer, ACITransformerBlock, RMSNorm
from .modules import (
    WorkingMemory,
    PersistentMemory,
    ReasoningModule,
    PlanningModule,
    MetacognitionModule,
    GenerationModule,
    create_cognitive_modules,
)
from .model import ACIModel, ACIOutput, create_model

__all__ = [
    "ACIConfig",
    "get_config",
    "get_t4_config",
    "has_tpu",
    "get_tpu_devices",
    "ACITransformer",
    "ACITransformerBlock",
    "RMSNorm",
    "WorkingMemory",
    "PersistentMemory",
    "ReasoningModule",
    "PlanningModule",
    "MetacognitionModule",
    "GenerationModule",
    "create_cognitive_modules",
    "ACIModel",
    "ACIOutput",
    "create_model",
]
