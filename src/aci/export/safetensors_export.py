"""
Export ACI model weights to Safetensors format.

Safetensors is the recommended universal distribution format:
- No pickle deserialization vulnerability (unlike PyTorch .pt/.pth)
- Memory-mapped fast loading (no full-file read into RAM)
- Hugging Face native support (from_pretrained works out of the box)
- Cross-platform: CPU/GPU agnostic, works on Windows/Linux/macOS
- Actively maintained by Hugging Face
"""
from pathlib import Path
from typing import Optional, Dict

import torch

try:
    from safetensors.torch import save_model as _safetensors_save_model
    _SAFETENSORS_AVAILABLE = True
except ImportError:  # pragma: no cover - handled at call time
    _SAFETENSORS_AVAILABLE = False


def export_safetensors(
    model: torch.nn.Module,
    output_path: str | Path,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Export model to Safetensors format.

    Uses ``safetensors.torch.save_model`` which correctly handles shared
    (tied) tensors such as input/output embedding matrices.

    Args:
        model: PyTorch model to export.
        output_path: Path to save the .safetensors file.
        metadata: Optional metadata dict embedded in the file header.

    Returns:
        Path to the saved file.

    Raises:
        ImportError: If safetensors is not installed.
        ValueError: If the model has no parameters.
    """
    if not _SAFETENSORS_AVAILABLE:
        raise ImportError(
            "safetensors is not installed. Install with: pip install safetensors"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(list(model.parameters())) == 0:
        raise ValueError("Model has no parameters to export.")

    _safetensors_save_model(model, str(output_path), metadata=metadata)
    return output_path


def save_safetensors(
    model: torch.nn.Module,
    output_dir: str | Path = "dist/safetensors",
    filename: str = "model.safetensors",
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Convenience: save model to the default Safetensors directory.
    """
    return export_safetensors(
        model,
        Path(output_dir) / filename,
        metadata=metadata,
    )
