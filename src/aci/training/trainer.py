"""
ACI Next - Training Pipeline with GPU Optimization for T4.
"""
import os
import math
import time
import json
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Iterator
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
# Use new torch.amp API (torch.cuda.amp is deprecated)
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP

from ..model import ACIModel, ACIConfig, ACIOutput
from ..data.loader import DataConfig, create_all_dataloaders


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Model
    model_config: ACIConfig
    
    # Data
    data_config: DataConfig
    
    # Training
    max_steps: int = 100000
    warmup_steps: int = 1000
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    
    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    
    # Mixed precision
    bf16: bool = True
    fp16: bool = False
    
    # Logging
    logging_steps: int = 50
    eval_steps: int = 2500
    save_steps: int = 5000
    
    # Checkpointing
    output_dir: str = "checkpoints"
    save_total_limit: int = 3
    keep_best: bool = True
    
    # Distributed
    ddp: bool = False
    local_rank: int = -1
    
    # Gradient checkpointing
    gradient_checkpointing: bool = True
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 1e-4
    
    # WandB
    use_wandb: bool = False
    wandb_project: str = "aci-next"
    wandb_entity: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    
    # T4 Optimization
    channels_last: bool = True
    compile_model: bool = False  # torch.compile
    
    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)


class ACITrainer:
    """
    ACI Next Trainer with T4 GPU optimization.
    Supports mixed precision, gradient accumulation, DDP, and checkpointing.
    """
    
    def __init__(
        self,
        model: ACIModel,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_dataloader
        self.eval_loader = eval_dataloader
        self.test_loader = test_dataloader
        
        # Device setup (from model_config which has device field)
        model_device = getattr(config.model_config, 'device', None)
        if model_device:
            self.device = torch.device(model_device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)
        
        # Torch compile (PyTorch 2.0+) — must be done BEFORE DDP wrapping
        # so DDP wraps the compiled model, not the other way around
        if config.compile_model and hasattr(torch, 'compile'):
            self.model = torch.compile(self.model, mode="reduce-overhead", fullgraph=False)

        # DDP setup — wraps compiled model if compile was used
        self.ddp = config.ddp
        if self.ddp:
            # After CUDA_VISIBLE_DEVICES is set, each process sees only one GPU at index 0
            self.model = DDP(
                self.model,
                device_ids=[0],
                output_device=0,
                find_unused_parameters=config.model_config.ddp_find_unused_parameters,
            )
        
        # Channels last memory format - NOT recommended for transformers (NLC format)
        # Disabled by default. Enable only for CNNs.
        # if config.channels_last:
        #     self.model = self.model.to(memory_format=torch.channels_last)
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Mixed precision
        self.use_amp = config.bf16 or config.fp16
        # GradScaler only needed for fp16; bf16 doesn't need scaling
        # Note: GradScaler(device=...) keyword, not positional (positional = enabled)
        if config.fp16:
            self.scaler = GradScaler(device='cuda')
        else:
            self.scaler = None
        self.autocast_dtype = torch.bfloat16 if config.bf16 else torch.float16
        
        # Gradient accumulation
        self.accum_steps = config.gradient_accumulation_steps
        self.max_grad_norm = config.max_grad_norm
        
        # Training state
        self.step = 0
        self.epoch = 0
        self.best_eval_loss = float('inf')
        self.total_tokens = 0
        self.start_time = time.time()
        
        # Early stopping
        self.early_stopping_counter = 0
        
        # WandB
        self.wandb_run = None
        if config.use_wandb and (not self.ddp or config.local_rank == 0):
            self._init_wandb()
        
        # Output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Logging
        self._print_training_info()
    
    def _create_optimizer(self) -> AdamW:
        """Create optimizer with weight decay separation."""
        decay_params = []
        no_decay_params = []
        
        model = self.model.module if self.ddp else self.model
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name.lower() or "layernorm" in name.lower() or "embedding" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        return AdamW(
            optimizer_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
            fused=torch.cuda.is_available(),  # Fused AdamW is CUDA-only
        )
    
    def _create_scheduler(self) -> LambdaLR:
        """Cosine schedule with warmup."""
        warmup = self.config.warmup_steps
        total = self.config.max_steps
        min_lr_ratio = self.config.model_config.min_lr / self.config.learning_rate
        
        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1 - min_lr_ratio) * cosine
        
        return LambdaLR(self.optimizer, lr_lambda)
    
    def _init_wandb(self):
        """Initialize Weights & Biases."""
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                tags=self.config.wandb_tags,
                config=self.config.__dict__,
            )
        except ImportError:
            print("wandb not installed, skipping...")
    
    def _print_training_info(self):
        """Print training configuration info."""
        if self.ddp and self.config.local_rank != 0:
            return
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print("=" * 70)
        print("ACI Next Training Configuration")
        print("=" * 70)
        print(f"Model parameters:      {total_params / 1e6:.2f}M total, {trainable_params / 1e6:.2f}M trainable")
        print(f"Device:                {self.device}")
        print(f"Mixed precision:       bf16={self.config.bf16}, fp16={self.config.fp16}")
        print(f"Gradient accum steps:  {self.config.gradient_accumulation_steps}")
        print(f"Effective batch size:  {self.config.model_config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"Max steps:             {self.config.max_steps:,}")
        print(f"Warmup steps:          {self.config.warmup_steps:,}")
        print(f"Learning rate:         {self.config.learning_rate}")
        print(f"Weight decay:          {self.config.weight_decay}")
        print(f"Gradient checkpointing: {self.config.gradient_checkpointing}")
        print(f"Channels last:         {self.config.channels_last}")
        print(f"Compile model:         {self.config.compile_model}")
        print(f"DDP:                   {self.ddp}")
        if self.ddp:
            print(f"Local rank:            {self.config.local_rank}")
        print(f"Output dir:            {self.config.output_dir}")
        print("=" * 70)
        
        # GPU memory info
        if self.device.type == 'cuda':
            # In DDP, each process has its own device (cuda:0 after CUDA_VISIBLE_DEVICES)
            device_idx = self.device.index if self.device.index is not None else 0
            gpu_mem = torch.cuda.get_device_properties(device_idx).total_memory / 1e9
            print(f"GPU Memory:            {gpu_mem:.1f} GB")
            print(f"Optimizer states:      ~{trainable_params * 2 * 4 / 1e9:.2f} GB (fp32)")
            print(f"Gradients:             ~{trainable_params * 4 / 1e9:.2f} GB")
            act_mem = (self.config.model_config.batch_size * 
                      self.config.model_config.max_seq_length * 
                      self.config.model_config.hidden_size * 4 * 
                      self.config.model_config.num_layers / 1e9)
            print(f"Activations (est):     ~{act_mem:.2f} GB")
        print("=" * 70)
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step with gradient accumulation."""
        self.model.train()
        
        # Move to device
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        
        # Forward pass with AMP
        with autocast('cuda', dtype=self.autocast_dtype, enabled=self.use_amp):
            outputs: ACIOutput = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            loss = outputs.loss
        
        # Scale loss for accumulation
        loss = loss / self.accum_steps
        
        # Backward
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Collect metrics
        metrics = {
            "loss": loss.item() * self.accum_steps,
            "lr": self.scheduler.get_last_lr()[0],
        }
        
        # Cognitive loss components
        if outputs.cognitive_losses:
            for k, v in outputs.cognitive_losses.items():
                metrics[f"loss/{k}"] = v.item()
        
        if outputs.planning_loss is not None:
            metrics["loss/planning"] = outputs.planning_loss.item()
        
        if outputs.metacognition and "calibration_loss" in outputs.metacognition:
            cal = outputs.metacognition["calibration_loss"]
            if cal is not None:
                metrics["loss/calibration"] = cal.item()
        
        if outputs.generation and "hypothesis_loss" in outputs.generation:
            hyp = outputs.generation["hypothesis_loss"]
            if hyp is not None:
                metrics["loss/generation"] = hyp.item()
        
        if outputs.reasoning_halt is not None:
            metrics["reasoning/halt_mean"] = outputs.reasoning_halt.mean().item()
        
        if outputs.metacognition:
            meta = outputs.metacognition
            metrics["meta/confidence"] = meta["confidence"].mean().item()
            metrics["meta/uncertainty"] = meta["uncertainty"].mean().item()
            metrics["meta/error_prob"] = meta["error_prob"].mean().item()
        
        if outputs.generation:
            metrics["gen/novelty"] = outputs.generation["novelty"].mean().item()
        
        return metrics
    
    def optimizer_step(self) -> Dict[str, float]:
        """Perform optimizer step with gradient clipping."""
        metrics = {}
        
        if self.scaler is not None:
            # fp16 with gradient scaling
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # bf16 or fp32 without gradient scaling
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )
            self.optimizer.step()
        
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        
        metrics["grad_norm"] = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
        return metrics
    
    @torch.no_grad()
    def evaluate(self, dataloader: Optional[DataLoader] = None, num_batches: int = 100) -> Dict[str, float]:
        """Evaluation loop."""
        loader = dataloader or self.eval_loader
        if loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        total_correct = 0
        count = 0
        
        for batch in loader:
            if count >= num_batches:
                break
            
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            
            with autocast('cuda', dtype=self.autocast_dtype, enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
            
            loss = outputs.loss
            total_loss += loss.item() * labels.numel()
            total_tokens += (labels != -100).sum().item()
            
            # Accuracy
            shift_logits = outputs.logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            preds = shift_logits.argmax(-1)
            mask = shift_labels != -100
            total_correct += (preds[mask] == shift_labels[mask]).sum().item()
            
            count += 1
        
        avg_loss = total_loss / max(1, total_tokens)
        ppl = math.exp(min(avg_loss, 20))
        acc = total_correct / max(1, total_tokens)
        
        return {
            "eval_loss": avg_loss,
            "eval_ppl": ppl,
            "eval_acc": acc,
        }
    
    def save_checkpoint(self, path: str, is_best: bool = False):
        """Save model checkpoint."""
        model_to_save = self.model.module if self.ddp else self.model
        
        checkpoint = {
            "model": model_to_save.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "config": self.config.model_config,
            "training_config": self.config.__dict__,
            "step": self.step,
            "epoch": self.epoch,
            "best_eval_loss": self.best_eval_loss,
            "total_tokens": self.total_tokens,
        }
        
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = Path(path).parent / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        model_to_load = self.model.module if self.ddp else self.model
        model_to_load.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.step = checkpoint["step"]
        self.epoch = checkpoint["epoch"]
        self.best_eval_loss = checkpoint["best_eval_loss"]
        self.total_tokens = checkpoint["total_tokens"]
        print(f"Loaded checkpoint from {path} (step {self.step})")
    
    def train(self):
        """Main training loop."""
        # Determine if this is the main process for logging
        is_main_process = not self.ddp or self.config.local_rank == 0
        
        if not is_main_process:
            # Suppress logging for non-zero ranks
            import logging
            logging.getLogger().setLevel(logging.WARNING)
        
        if is_main_process:
            print(f"\nStarting training for {self.config.max_steps:,} steps...")
            print(f"Eval every: {self.config.eval_steps:,} | Save every: {self.config.save_steps:,}")
            print(f"Logging every: {self.config.logging_steps:,}")
        
        self.model.train()
        accum_loss = 0.0
        step_metrics = {}
        
        try:
            while self.step < self.config.max_steps:
                self.epoch += 1
                
                for batch in self.train_loader:
                    # Training step
                    metrics = self.train_step(batch)
                    accum_loss += metrics["loss"]
                    
                    # Optimizer step
                    if (self.step + 1) % self.accum_steps == 0:
                        opt_metrics = self.optimizer_step()
                        metrics.update(opt_metrics)
                        
                        # Logging
                        self.step += 1
                        step_metrics = metrics
                        self.total_tokens += sum(
                            (batch["labels"] != -100).sum().item() 
                            for _ in range(self.accum_steps)
                        )
                        
                        if self.step % self.config.logging_steps == 0:
                            if is_main_process:
                                self._log_step(step_metrics, accum_loss / self.config.logging_steps)
                            accum_loss = 0.0
                        
                        # Evaluation (only on main process)
                        if self.step % self.config.eval_steps == 0:
                            if is_main_process:
                                eval_metrics = self.evaluate()
                                self._log_eval(eval_metrics)
                                
                                # Save best
                                if eval_metrics.get("eval_loss", float('inf')) < self.best_eval_loss - self.config.early_stopping_threshold:
                                    self.best_eval_loss = eval_metrics["eval_loss"]
                                    self.early_stopping_counter = 0
                                    self.save_checkpoint(
                                        str(self.output_dir / f"checkpoint_step_{self.step}.pt"),
                                        is_best=True
                                    )
                                else:
                                    self.early_stopping_counter += 1
                                    if self.early_stopping_counter >= self.config.early_stopping_patience:
                                        print(f"\nEarly stopping triggered after {self.early_stopping_counter} evaluations without improvement")
                                        return
                            else:
                                # Non-main processes still need to evaluate for synchronization
                                _ = self.evaluate()
                        
                        # Regular checkpoint (only on main process)
                        if self.step % self.config.save_steps == 0:
                            if is_main_process:
                                self.save_checkpoint(
                                    str(self.output_dir / f"checkpoint_step_{self.step}.pt")
                                )
                                # Clean old checkpoints
                                self._cleanup_checkpoints()
                        
                        # Check max steps
                        if self.step >= self.config.max_steps:
                            if is_main_process:
                                print(f"\nReached max steps ({self.config.max_steps}). Training complete.")
                                self.save_checkpoint(str(self.output_dir / "final_model.pt"))
                            return
                
                if is_main_process:
                    print(f"Epoch {self.epoch} completed. Step: {self.step}")
        
        except KeyboardInterrupt:
            if is_main_process:
                print("\nInterrupted. Saving checkpoint...")
                self.save_checkpoint(str(self.output_dir / f"interrupted_step_{self.step}.pt"))
        except Exception as e:
            if is_main_process:
                print(f"\nTraining failed: {e}")
                import traceback
                traceback.print_exc()
            self.save_checkpoint(str(self.output_dir / f"crashed_step_{self.step}.pt"))
            raise
    
    def _log_step(self, metrics: Dict[str, float], avg_loss: float):
        elapsed = time.time() - self.start_time
        steps_per_sec = self.step / elapsed
        eta_seconds = (self.config.max_steps - self.step) / max(steps_per_sec, 1e-6)
        
        log_str = (
            f"Step {self.step:6d}/{self.config.max_steps} | "
            f"Loss: {avg_loss:.4f} | "
            f"LR: {metrics.get('lr', 0):.2e} | "
            f"Grad: {metrics.get('grad_norm', 0):.2f} | "
            f"Conf: {metrics.get('meta/confidence', 0):.3f} | "
            f"{steps_per_sec:.2f} step/s | "
            f"ETA: {eta_seconds/3600:.1f}h"
        )
        
        # Add cognitive losses
        cognitive_losses = [f"{k}: {v:.4f}" for k, v in metrics.items() if k.startswith("loss/")]
        if cognitive_losses:
            log_str += f" | {' '.join(cognitive_losses)}"
        
        print(log_str)
        
        # WandB logging
        if self.wandb_run:
            try:
                import wandb
                wandb.log({**metrics, "step": self.step, "epoch": self.epoch, "elapsed_min": elapsed/60})
            except:
                pass
    
    def _log_eval(self, metrics: Dict[str, float]):
        print(f"  >>> EVAL: Loss: {metrics.get('eval_loss', 0):.4f} | PPL: {metrics.get('eval_ppl', 0):.2f} | Acc: {metrics.get('eval_acc', 0):.4f}")
        
        if self.wandb_run:
            try:
                import wandb
                wandb.log({f"eval/{k}": v for k, v in metrics.items()}, step=self.step)
            except:
                pass
    
    def _cleanup_checkpoints(self):
        """Remove old checkpoints beyond save_total_limit."""
        checkpoints = sorted(self.output_dir.glob("checkpoint_step_*.pt"))
        while len(checkpoints) > self.config.save_total_limit:
            oldest = checkpoints.pop(0)
            try:
                oldest.unlink()
            except:
                pass


def create_trainer(
    model: ACIModel,
    config: TrainingConfig,
    train_dataloader: DataLoader,
    eval_dataloader: Optional[DataLoader] = None,
    test_dataloader: Optional[DataLoader] = None,
) -> ACITrainer:
    """Factory function to create trainer."""
    return ACITrainer(model, config, train_dataloader, eval_dataloader, test_dataloader)