"""
Training utilities for ACI Next.
"""
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
# Use new torch.amp API (torch.cuda.amp is deprecated)
from torch.amp import GradScaler, autocast
from contextlib import contextmanager
from typing import Optional, Dict, Any, List, Iterator
from pathlib import Path


def get_optimizer(
    model: nn.Module,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> AdamW:
    """Create optimizer with weight decay separation."""
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name.lower() or "layernorm" in name.lower() or "embedding" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optimizer_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    
    return AdamW(
        optimizer_groups,
        lr=learning_rate,
        betas=(0.9, 0.95),
        eps=eps,
        fused=torch.cuda.is_available(),  # Fused AdamW is CUDA-only
    )


def get_scheduler(
    optimizer: AdamW,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
    scheduler_type: str = "cosine",
) -> LambdaLR:
    """Create learning rate scheduler."""
    
    if scheduler_type == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1 - min_lr_ratio) * cosine
    
    elif scheduler_type == "linear":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            return max(min_lr_ratio, 1.0 - (step - warmup_steps) / max(1, max_steps - warmup_steps))
    
    elif scheduler_type == "constant":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            return 1.0
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return LambdaLR(optimizer, lr_lambda)


def clip_grad_norm(
    parameters: Iterator[torch.Tensor],
    max_norm: float = 1.0,
    norm_type: float = 2.0,
) -> torch.Tensor:
    """Clip gradient norm."""
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


@contextmanager
def get_mixed_precision_context(
    enabled: bool = True,
    dtype: torch.dtype = torch.bfloat16,
):
    """Context manager for mixed precision."""
    if enabled:
        with autocast('cuda', dtype=dtype):
            yield
    else:
        yield


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    epoch: int,
    best_loss: float,
    config: Optional[Dict] = None,
    **kwargs,
):
    """Save training checkpoint."""
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "best_loss": best_loss,
        "config": config,
    }
    checkpoint.update(kwargs)
    
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None,
    map_location: Optional[str] = None,
) -> Dict[str, Any]:
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location=map_location or "cpu")
    
    model.load_state_dict(checkpoint["model"])
    
    if optimizer and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    
    if scheduler and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    
    return checkpoint


def get_memory_stats() -> Dict[str, float]:
    """Get GPU memory statistics."""
    if not torch.cuda.is_available():
        return {}
    
    return {
        "allocated_gb": torch.cuda.memory_allocated() / 1e9,
        "reserved_gb": torch.cuda.memory_reserved() / 1e9,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
    }


def reset_peak_memory():
    """Reset peak memory stats."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def estimate_model_memory(model: torch.nn.Module, batch_size: int, seq_len: int, hidden_size: int) -> Dict[str, float]:
    """Estimate memory usage for model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Model parameters (fp32 for optimizer states)
    param_mem = trainable_params * 4 * 2  # params + gradients
    optimizer_mem = trainable_params * 4 * 2  # Adam states (m, v)
    
    # Activations (rough estimate)
    act_mem = batch_size * seq_len * hidden_size * 4 * 2  # bf16 + fp32
    
    total = (param_mem + optimizer_mem + act_mem) / 1e9
    
    return {
        "parameters_gb": trainable_params * 4 / 1e9,
        "optimizer_states_gb": trainable_params * 8 / 1e9,
        "activations_gb": act_mem / 1e9,
        "total_estimated_gb": total,
    }


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_gpu_info() -> Dict[str, Any]:
    """Get GPU information."""
    if not torch.cuda.is_available():
        return {"available": False}
    
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "total_memory_gb": props.total_memory / 1e9,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def print_gpu_memory():
    """Print current GPU memory usage."""
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9
    max_reserved = torch.cuda.max_memory_reserved() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    print(f"GPU Memory: {allocated:.2f}/{reserved:.2f} GB allocated/reserved")
    print(f"Peak: {max_allocated:.2f}/{max_reserved:.2f} GB")
    print(f"Total: {total:.2f} GB ({allocated/total*100:.1f}% used)")


def get_parameter_stats(model: nn.Module) -> Dict[str, int]:
    """Get parameter statistics."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    # By module
    by_module = {}
    for name, module in model.named_modules():
        if list(module.children()):  # Skip leaf modules
            continue
        module_params = sum(p.numel() for p in module.parameters())
        if module_params > 0:
            by_module[name] = module_params
    
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "by_module": by_module,
    }


def format_number(n: int) -> str:
    """Format large numbers with commas."""
    return f"{n:,}"


def format_time(seconds: float) -> str:
    """Format seconds to human readable time."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"