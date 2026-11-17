"""
Configuration for ACI Next v2 — integrated cognitive architecture with curriculum training.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Literal, Dict, Any
from pathlib import Path
import json


@dataclass
class ACIConfig:
    """Full configuration for ACI Next v2 model + cognitive system + tools + curriculum."""

    # ============================================================
    # Model Architecture
    # ============================================================
    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_kv_heads: Optional[int] = None  # GQA, defaults to num_heads
    intermediate_size: int = 3072
    max_position_embeddings: int = 4096

    # Normalization
    layer_norm_eps: float = 1e-5
    rms_norm: bool = True

    # Dropout
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0

    # Initialization
    initializer_range: float = 0.02

    # Positional embeddings
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    use_rope: bool = True

    # Attention
    attention_bias: bool = False
    use_flash_attention: bool = True
    sliding_window: Optional[int] = None

    # ============================================================
    # Cognitive Module Sizes
    # ============================================================
    working_memory_slots: int = 8
    working_memory_dim: int = 256
    persistent_memory_size: int = 2048
    persistent_memory_dim: int = 256
    reasoning_depth: int = 4
    planning_horizon: int = 8

    # ============================================================
    # Soul / Persona (soul.md integration)
    # ============================================================
    soul_path: str = "soul.md"
    soul_text: Optional[str] = None  # Loaded at runtime
    system_prompt: Optional[str] = None  # Override for soul text

    # ============================================================
    # JSON Output Contract
    # ============================================================
    json_output: bool = True  # Force all model output to be valid JSON
    json_schema_strict: bool = True

    # ============================================================
    # Training
    # ============================================================
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    warmup_steps: int = 1000
    max_steps: int = 100000
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    min_lr: float = 3e-5

    # Mixed precision
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True

    # Gradient checkpointing
    gradient_checkpointing: bool = True

    # Data
    max_seq_length: int = 2048
    num_workers: int = 4
    prefetch_factor: int = 4

    # Checkpointing
    save_steps: int = 5000
    eval_steps: int = 2500
    logging_steps: int = 50
    output_dir: str = "checkpoints"

    # Tokenizer
    tokenizer_name: str = "gpt2"

    # Device
    device: str = "cuda"

    # Distributed
    ddp_backend: str = "nccl"
    ddp_find_unused_parameters: bool = False

    # ============================================================
    # Cognitive Loss Weights
    # ============================================================
    cognitive_loss_weight: float = 0.1
    halt_loss_weight: float = 0.01
    confidence_loss_weight: float = 0.05
    planning_loss_weight: float = 0.1
    generation_loss_weight: float = 0.1

    # ============================================================
    # Advanced Features
    # ============================================================
    use_moe: bool = False
    num_experts: int = 8
    num_experts_per_token: int = 2
    moe_capacity_factor: float = 1.25
    moe_dropout: float = 0.0

    # Multi-token prediction
    num_future_tokens: int = 0  # 0 = disabled

    # ============================================================
    # Curriculum Learning
    # ============================================================
    curriculum_stage: int = 1  # 1-5
    curriculum_path: str = "configs/curriculum.json"
    curriculum_config: Optional[Dict[str, Any]] = None  # Loaded at runtime

    # ============================================================
    # VRAM Tier
    # ============================================================
    vram_gb: int = 16  # GPU VRAM in GB: tiny=2, small=6, base=16, medium=24, large=48, huge=128

    # ============================================================
    # Validation
    # ============================================================
    def __post_init__(self):
        # Validate dimensions
        assert self.hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        assert self.num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.head_dim = self.hidden_size // self.num_heads

        # Resolve project root for bundled files (soul.md, curriculum.json)
        _project_root = Path(__file__).resolve().parents[3]

        # Load soul.md if present (try CWD first, then project root)
        if self.soul_text is None:
            for _path in [Path(self.soul_path), _project_root / self.soul_path]:
                if _path.exists():
                    try:
                        self.soul_text = _path.read_text(encoding="utf-8")
                    except Exception:
                        self.soul_text = None
                    break

        # Load curriculum if present (try CWD first, then project root)
        if self.curriculum_config is None:
            for _path in [Path(self.curriculum_path), _project_root / self.curriculum_path]:
                if _path.exists():
                    try:
                        self.curriculum_config = json.loads(_path.read_text(encoding="utf-8"))
                    except Exception:
                        self.curriculum_config = None
                    break

    @property
    def num_parameters(self) -> int:
        """Estimate parameter count."""
        emb_params = self.vocab_size * self.hidden_size

        if self.num_kv_heads == self.num_heads:
            attn_params = 4 * self.hidden_size * self.hidden_size
        else:
            attn_params = 2 * self.hidden_size * self.hidden_size + \
                          2 * self.hidden_size * self.head_dim * self.num_kv_heads

        ffn_params = 3 * self.hidden_size * self.intermediate_size
        norm_params = 2 * self.hidden_size
        per_layer = attn_params + ffn_params + norm_params

        if self.use_moe:
            moe_params = self.num_experts * 2 * self.hidden_size * (self.intermediate_size // self.num_experts)
            per_layer += moe_params

        layers = per_layer * self.num_layers
        head_params = self.hidden_size * self.vocab_size

        cognitive = (
            self.working_memory_slots * self.working_memory_dim * 4 +
            self.persistent_memory_size * self.persistent_memory_dim * 4 +
            self.hidden_size * self.reasoning_depth * 4 +
            self.hidden_size * self.planning_horizon * 4 +
            self.hidden_size * 4
        )

        return emb_params + layers + head_params + cognitive

    def print_config(self):
        print("=" * 70)
        print("ACI Next v2 Configuration")
        print("=" * 70)
        print(f"Vocab size:              {self.vocab_size:,}")
        print(f"Hidden size:             {self.hidden_size}")
        print(f"Layers:                  {self.num_layers}")
        print(f"Heads:                   {self.num_heads} (KV: {self.num_kv_heads})")
        print(f"Head dim:                {self.head_dim}")
        print(f"Intermediate size:       {self.intermediate_size}")
        print(f"Max seq length:          {self.max_position_embeddings}")
        print(f"Working memory:          {self.working_memory_slots} slots x {self.working_memory_dim}")
        print(f"Persistent memory:       {self.persistent_memory_size} x {self.persistent_memory_dim}")
        print(f"Reasoning depth:         {self.reasoning_depth}")
        print(f"Planning horizon:        {self.planning_horizon}")
        print(f"Estimated params:        {self.num_parameters / 1e6:.1f}M")
        print(f"Batch size:              {self.batch_size} (accum x{self.gradient_accumulation_steps})")
        print(f"Effective batch size:    {self.batch_size * self.gradient_accumulation_steps}")
        print(f"Learning rate:           {self.learning_rate}")
        print(f"Max steps:               {self.max_steps:,}")
        print(f"Mixed precision:         bf16={self.bf16}, fp16={self.fp16}")
        print(f"Gradient checkpointing:  {self.gradient_checkpointing}")
        print(f"Flash attention:         {self.use_flash_attention}")
        print(f"Device:                  {self.device}")
        print(f"Output dir:              {self.output_dir}")
        print(f"Soul loaded:             {self.soul_text is not None}")
        print(f"JSON output:             {self.json_output}")
        print(f"Curriculum stage:        {self.curriculum_stage}")
        print(f"VRAM tier:               {self.vram_gb} GB")
        print("=" * 70)


def has_tpu() -> bool:
    """Check if TPU is available via torch_xla."""
    try:
        import torch_xla  # noqa: F401
        import torch_xla.core.xla_model as xm  # noqa: F401
        return True
    except ImportError:
        return False


def get_tpu_devices() -> list:
    """Get list of available TPU devices."""
    if not has_tpu():
        return []
    import torch_xla.core.xla_model as xm
    return [f"xla:{i}" for i in range(xm.xrt_world_size())]


def get_config(preset: str = "base") -> ACIConfig:
    """Get a preset configuration.

    VRAM tiers (GPU):
        tiny:    2 GB VRAM   (testing, CI)
        small:   4-8 GB VRAM (development)
        base:    8-16 GB VRAM (T4, production)
        medium:  16-32 GB VRAM (large scale)
        large:   32-64 GB VRAM (research)
        huge:    64-128 GB VRAM (maximum)

    TPU tiers:
        tpu_v2:   TPU v2-8, 8 cores, 64GB HBM per core
        tpu_v3:   TPU v3-8, 8 cores, 32GB HBM per core
        tpu_v4:   TPU v4-4, 4 cores, 32GB HBM per core
        tpu_v5e:  TPU v5e, 4/16 cores, 16GB HBM per core

    MoE tiers:
        moe_small: 8 experts, 2 per token
        moe_base:  16 experts, 2 per token

    Other:
        t4: NVIDIA T4 optimized (16GB VRAM)
    """

    if preset == "tiny":
        return ACIConfig(
            vocab_size=16000, hidden_size=256, num_layers=4, num_heads=4,
            intermediate_size=1024, max_position_embeddings=1024,
            working_memory_slots=4, working_memory_dim=128,
            persistent_memory_size=512, persistent_memory_dim=128,
            reasoning_depth=2, planning_horizon=4,
            batch_size=2, gradient_accumulation_steps=16,
            max_steps=10000, learning_rate=5e-4, bf16=False, fp16=False,
            vram_gb=2,
        )

    elif preset == "small":
        return ACIConfig(
            vocab_size=32000, hidden_size=512, num_layers=8, num_heads=8,
            intermediate_size=2048, max_position_embeddings=2048,
            working_memory_slots=6, working_memory_dim=256,
            persistent_memory_size=1024, persistent_memory_dim=256,
            reasoning_depth=3, planning_horizon=6,
            batch_size=4, gradient_accumulation_steps=8,
            max_steps=50000, learning_rate=3e-4,
            vram_gb=6,
        )

    elif preset == "base":
        return ACIConfig(
            vocab_size=32000, hidden_size=768, num_layers=12, num_heads=12,
            intermediate_size=3072, max_position_embeddings=4096,
            working_memory_slots=8, working_memory_dim=256,
            persistent_memory_size=2048, persistent_memory_dim=256,
            reasoning_depth=4, planning_horizon=8,
            batch_size=8, gradient_accumulation_steps=4,
            max_steps=100000, learning_rate=3e-4,
            vram_gb=16,
        )

    elif preset == "medium":
        return ACIConfig(
            vocab_size=64000, hidden_size=1024, num_layers=16, num_heads=16,
            intermediate_size=4096, max_position_embeddings=8192,
            working_memory_slots=12, working_memory_dim=512,
            persistent_memory_size=4096, persistent_memory_dim=512,
            reasoning_depth=6, planning_horizon=10,
            batch_size=4, gradient_accumulation_steps=8,
            max_steps=200000, learning_rate=2e-4,
            vram_gb=24,
        )

    elif preset == "large":
        return ACIConfig(
            vocab_size=128000, hidden_size=1536, num_layers=24, num_heads=24,
            intermediate_size=6144, max_position_embeddings=16384,
            working_memory_slots=16, working_memory_dim=512,
            persistent_memory_size=8192, persistent_memory_dim=512,
            reasoning_depth=8, planning_horizon=12,
            batch_size=2, gradient_accumulation_steps=16,
            max_steps=500000, learning_rate=1.5e-4,
            vram_gb=48,
        )

    elif preset == "huge":
        return ACIConfig(
            vocab_size=128000, hidden_size=2048, num_layers=32, num_heads=32,
            intermediate_size=8192, max_position_embeddings=32768,
            working_memory_slots=32, working_memory_dim=1024,
            persistent_memory_size=16384, persistent_memory_dim=1024,
            reasoning_depth=12, planning_horizon=16,
            batch_size=1, gradient_accumulation_steps=32,
            max_steps=1000000, learning_rate=1e-4,
            vram_gb=128,
        )

    elif preset == "moe_small":
        return ACIConfig(
            vocab_size=32000, hidden_size=512, num_layers=12, num_heads=8,
            intermediate_size=2048, max_position_embeddings=4096,
            use_moe=True, num_experts=8, num_experts_per_token=2,
            batch_size=4, gradient_accumulation_steps=8, max_steps=50000,
            vram_gb=8,
        )

    elif preset == "moe_base":
        return ACIConfig(
            vocab_size=64000, hidden_size=768, num_layers=16, num_heads=12,
            intermediate_size=3072, max_position_embeddings=8192,
            use_moe=True, num_experts=16, num_experts_per_token=2,
            batch_size=4, gradient_accumulation_steps=4, max_steps=100000,
            vram_gb=24,
        )

    elif preset == "t4":
        return ACIConfig(
            vocab_size=32000, hidden_size=768, num_layers=12, num_heads=12,
            num_kv_heads=4, intermediate_size=3072, max_position_embeddings=4096,
            working_memory_slots=8, working_memory_dim=256,
            persistent_memory_size=2048, persistent_memory_dim=256,
            reasoning_depth=4, planning_horizon=8,
            batch_size=2, gradient_accumulation_steps=16,
            max_steps=100000, learning_rate=3e-4,
            bf16=True, gradient_checkpointing=True, use_flash_attention=True,
            use_moe=False, max_seq_length=2048,
            vram_gb=16,
        )

    # ============================================================
    # TPU Presets
    # ============================================================
    elif preset == "tpu_v2":
        return ACIConfig(
            vocab_size=32000, hidden_size=768, num_layers=12, num_heads=12,
            intermediate_size=3072, max_position_embeddings=4096,
            working_memory_slots=8, working_memory_dim=256,
            persistent_memory_size=2048, persistent_memory_dim=256,
            reasoning_depth=4, planning_horizon=8,
            batch_size=8, gradient_accumulation_steps=4,
            max_steps=100000, learning_rate=3e-4,
            bf16=True, gradient_checkpointing=True,
            use_moe=False, max_seq_length=2048,
            vram_gb=0,  # TPU uses HBM, not VRAM
        )

    elif preset == "tpu_v3":
        return ACIConfig(
            vocab_size=32000, hidden_size=1024, num_layers=16, num_heads=16,
            intermediate_size=4096, max_position_embeddings=8192,
            working_memory_slots=12, working_memory_dim=512,
            persistent_memory_size=4096, persistent_memory_dim=512,
            reasoning_depth=6, planning_horizon=10,
            batch_size=4, gradient_accumulation_steps=8,
            max_steps=200000, learning_rate=2e-4,
            bf16=True, gradient_checkpointing=True,
            use_moe=False, max_seq_length=4096,
            vram_gb=0,
        )

    elif preset == "tpu_v4":
        return ACIConfig(
            vocab_size=64000, hidden_size=1536, num_layers=24, num_heads=24,
            intermediate_size=6144, max_position_embeddings=16384,
            working_memory_slots=16, working_memory_dim=512,
            persistent_memory_size=8192, persistent_memory_dim=512,
            reasoning_depth=8, planning_horizon=12,
            batch_size=2, gradient_accumulation_steps=16,
            max_steps=500000, learning_rate=1.5e-4,
            bf16=True, gradient_checkpointing=True,
            use_moe=False, max_seq_length=8192,
            vram_gb=0,
        )

    elif preset == "tpu_v5e":
        return ACIConfig(
            vocab_size=32000, hidden_size=768, num_layers=12, num_heads=12,
            intermediate_size=3072, max_position_embeddings=4096,
            working_memory_slots=8, working_memory_dim=256,
            persistent_memory_size=2048, persistent_memory_dim=256,
            reasoning_depth=4, planning_horizon=8,
            batch_size=4, gradient_accumulation_steps=4,
            max_steps=100000, learning_rate=3e-4,
            bf16=True, gradient_checkpointing=True,
            use_moe=False, max_seq_length=2048,
            vram_gb=0,
        )

    else:
        raise ValueError(f"Unknown preset: {preset}")


def get_t4_config() -> ACIConfig:
    """Configuration optimized for NVIDIA T4 (16GB VRAM)."""
    return get_config("t4")
