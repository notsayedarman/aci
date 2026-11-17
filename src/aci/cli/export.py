#!/usr/bin/env python3
"""
ACI — Model export CLI.

Exports a trained ACI model to public distribution formats:

* Safetensors — universal, recommended, secure (no pickle)
* PyTorch (.bin) — training / fine-tuning checkpoints
* SHA-256 checksums — integrity verification for all artifacts

Usage:
    python -m aci.cli.export --preset tiny --output-dir dist
    python -m aci.cli.export --checkpoint dist/checkpoints/final_model.pt --formats safetensors checksums
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from aci.model import ACIModel, ACIConfig, get_config
from aci.export import export_safetensors, generate_checksums


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ACI model for public distribution",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint. If omitted, exports a fresh model from preset.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="tiny",
        choices=["tiny", "small", "base", "medium", "large", "huge", "moe_small", "moe_base", "t4"],
        help="Model preset (used when --checkpoint is omitted).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dist",
        help="Output directory for distribution artifacts.",
    )
    parser.add_argument(
        "--formats",
        type=str,
        nargs="+",
        default=["safetensors", "pytorch", "checksums"],
        choices=["safetensors", "pytorch", "checksums"],
        help="Formats to export.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to load model on (cuda/cpu).",
    )
    return parser.parse_args()


def load_model(args: argparse.Namespace) -> torch.nn.Module:
    """Load model from checkpoint or create from preset."""
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        config = ckpt.get("config", ACIConfig())
        if isinstance(config, dict):
            config = ACIConfig(**config)
        model = ACIModel(config)
        model.load_state_dict(ckpt["model"])
    else:
        config = get_config(args.preset)
        config.device = args.device
        model = ACIModel(config)

    model.to(args.device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model (preset={args.preset}, device={args.device})...")
    model = load_model(args)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params / 1e6:.2f}M")

    metadata = {
        "format": "safetensors",
        "model_type": "aci",
        "version": "1.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total_params": str(total_params),
        "device": args.device,
    }

    exported_files: list[str] = []

    if "safetensors" in args.formats:
        safetensors_dir = output_dir / "safetensors"
        safetensors_dir.mkdir(parents=True, exist_ok=True)
        out = export_safetensors(
            model,
            safetensors_dir / "model.safetensors",
            metadata=metadata,
        )
        print(f"Exported Safetensors: {out}")
        exported_files.append(str(out))

    if "pytorch" in args.formats:
        pytorch_dir = output_dir / "pytorch"
        pytorch_dir.mkdir(parents=True, exist_ok=True)
        out = pytorch_dir / "pytorch_model.bin"
        torch.save(model.state_dict(), str(out))
        print(f"Exported PyTorch: {out}")
        exported_files.append(str(out))

    if "checksums" in args.formats:
        checksums_dir = output_dir / "checksums"
        checksums_dir.mkdir(parents=True, exist_ok=True)
        generate_checksums(output_dir, checksums_dir / "SHA256SUMS")
        print(f"Wrote checksums: {checksums_dir / 'SHA256SUMS'}")
        exported_files.append(str(checksums_dir / "SHA256SUMS"))

    print(f"\nExport complete. {len(exported_files)} artifact(s) written to {output_dir}")


if __name__ == "__main__":
    main()
