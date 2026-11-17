#!/usr/bin/env python3
"""
ACI Next v2 — Curriculum Training Script.

Trains through all 5 curriculum stages in order:
1. Micro comprehension (1-5 lines)
2. Structure understanding
3. Combined reasoning
4. Cognitive integration
5. Integrated autonomy

Downloads datasets, processes them, and trains stage by stage.
"""
import argparse
import sys
import os

import torch
from aci.model import ACIModel, ACIConfig, get_config, get_t4_config
from aci.training import create_curriculum_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="ACI Next v2 Curriculum Training")
    parser.add_argument(
        "--preset", type=str, default="t4",
        choices=["tiny", "small", "base", "medium", "large", "huge",
                 "moe_small", "moe_base", "t4",
                 "tpu_v2", "tpu_v3", "tpu_v4", "tpu_v5e"],
        help="Model preset configuration",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to custom config JSON",
    )
    parser.add_argument(
        "--curriculum", type=str, default="configs/curriculum.json",
        help="Path to curriculum JSON",
    )
    parser.add_argument(
        "--start-stage", type=int, default=1, choices=[1, 2, 3, 4, 5],
        help="Starting curriculum stage (for resume)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device (cuda/cpu/tpu)",
    )
    parser.add_argument(
        "--tpu-cores", type=int, default=None,
        help="Number of TPU cores to use (auto-detected if not set)",
    )
    parser.add_argument(
        "--tokenizer", type=str, default="gpt2",
        help="Tokenizer name",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Override max training steps (overrides preset default)",
    )
    parser.add_argument(
        "--ddp", action="store_true",
        help="Enable DistributedDataParallel (multi-GPU). Use with torchrun.",
    )
    parser.add_argument(
        "--local-rank", type=int, default=-1,
        help="Local rank for DDP (set automatically by torchrun)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load model config
    if args.config:
        import json
        with open(args.config, "r") as f:
            config_dict = json.load(f)
        model_config = ACIConfig(**config_dict)
    elif args.preset == "t4":
        model_config = get_t4_config()
    else:
        model_config = get_config(args.preset)

    model_config.device = args.device
    model_config.curriculum_stage = args.start_stage
    model_config.ddp = args.ddp
    model_config.local_rank = args.local_rank

    # Override max_steps if --steps provided
    if args.steps is not None:
        model_config.max_steps = args.steps

    # Read LOCAL_RANK from environment (set by torchrun)
    if args.local_rank == -1:
        env_local_rank = os.environ.get("LOCAL_RANK")
        if env_local_rank is not None:
            model_config.local_rank = int(env_local_rank)
            model_config.ddp = True

    # For DDP, assign specific GPU per process
    if model_config.ddp and model_config.local_rank >= 0:
        model_config.device = f"cuda:{model_config.local_rank}"
        import os as _os
        _os.environ["CUDA_VISIBLE_DEVICES"] = str(model_config.local_rank)
        torch.cuda.set_device(model_config.local_rank)
        print(f"DDP: rank={model_config.local_rank}, device={model_config.device}")

    # TPU setup
    if args.device == "tpu":
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm
            dev = xm.xla_device()
            model_config.device = str(dev)
            if args.tpu_cores is not None:
                import os
                os.environ["XLA_USE_BF16"] = "1"
            print(f"TPU device: {dev}")
        except ImportError:
            raise ImportError(
                "torch_xla is required for TPU training. "
                "Install with: pip install torch_xla[tpu]"
            )

    model_config.print_config()

    # Create model
    print("\nInitializing model...")
    model = ACIModel(model_config)
    print(f"Model parameters: {model.get_num_params() / 1e6:.2f}M")

    # Create curriculum trainer
    trainer = create_curriculum_trainer(
        model=model,
        config=model_config,
        curriculum_path=args.curriculum,
    )

    # Run curriculum
    trainer.run()


if __name__ == "__main__":
    main()
