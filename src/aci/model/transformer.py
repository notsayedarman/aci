"""
Transformer backbone for ACI Next.
Clean, optimized implementation with modern best practices.
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ACIConfig


# ============================================================
# Core Components
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use float32 for numerical stability
        dtype = x.dtype
        x = x.float()
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm * self.weight).to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) with optional scaling."""
    
    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: int = 10000,
        scaling: Optional[dict] = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.scaling = scaling
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        
        # For scaling (e.g., NTK-aware, linear)
        self._scale = 1.0
        if scaling:
            if scaling.get("type") == "linear":
                self._scale = scaling.get("factor", 1.0)
            elif scaling.get("type") == "ntk":
                # NTK-aware scaling
                self._scale = scaling.get("factor", 1.0)
        
        self._cos_cached = None
        self._sin_cached = None
        self._seq_len_cached = 0
    
    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cos_cached is None or seq_len > self._seq_len_cached:
            self._seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            t = t * self._scale
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cached = emb.cos()[None, None, :, :]
            self._sin_cached = emb.sin()[None, None, :, :]
        
        return self._cos_cached[:, :, :seq_len], self._sin_cached[:, :, :seq_len]


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings."""
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims for RoPE."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


# ============================================================
# Attention
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention with GQA support, RoPE, and flash attention.
    """
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        
        # Projections
        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        
        # RoPE
        self.rope = RotaryEmbedding(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.rope_scaling,
        )
        
        # Dropout
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.hidden_dropout)
        
        # Flash attention flag
        self.use_flash = config.use_flash_attention
        self.sliding_window = config.sliding_window
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # RoPE
        cos, sin = self.rope(hidden_states, seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # KV cache
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        
        present = (k, v) if use_cache else None
        
        # Repeat K/V for GQA
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        
        # Attention
        if self.use_flash and self.training:
            # Use PyTorch's scaled_dot_product_attention (flash attention)
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                is_causal=attention_mask is None,
            )
        else:
            # Standard attention
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.config.attention_dropout, training=self.training)
            attn_output = torch.matmul(attn_weights, v)
        
        # Reshape
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        return attn_output, present


# ============================================================
# Feed-Forward Network
# ============================================================

class SwiGLU(nn.Module):
    """SwiGLU activation function."""
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.hidden_dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class FeedForward(nn.Module):
    """Feed-forward network with SwiGLU."""
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.swiglu = SwiGLU(config)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.swiglu(x)


# ============================================================
# MoE Layer (Optional)
# ============================================================

class MoELayer(nn.Module):
    """Mixture of Experts layer."""
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_token
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_size, config.intermediate_size // config.num_experts, bias=False),
                nn.SiLU(),
                nn.Linear(config.intermediate_size // config.num_experts, config.hidden_size, bias=False),
            )
            for _ in range(config.num_experts)
        ])
        
        # Gate
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.dropout = nn.Dropout(config.moe_dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.shape
        x_flat = x.view(-1, hidden_size)
        
        # Gate
        gate_logits = self.gate(x_flat)
        gate_weights = F.softmax(gate_logits, dim=-1)
        
        # Top-k selection
        topk_weights, topk_indices = gate_weights.topk(self.num_experts_per_token, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # Expert computation
        expert_outputs = torch.zeros_like(x_flat)
        for i in range(self.num_experts):
            mask = (topk_indices == i).any(dim=-1)
            if mask.any():
                expert_input = x_flat[mask]
                expert_out = self.experts[i](expert_input)
                expert_outputs[mask] = expert_out
        
        # Weighted combination
        output = (expert_outputs * topk_weights.sum(dim=-1, keepdim=True)).view(batch_size, seq_len, hidden_size)
        return output


# ============================================================
# Transformer Block
# ============================================================

class ACITransformerBlock(nn.Module):
    """Single transformer block with pre-norm and optional MoE."""
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.config = config
        
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        
        self.attn_norm = RMSNorm(config.hidden_size, config.layer_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.layer_norm_eps)
        
        self.use_moe = config.use_moe
        if config.use_moe:
            self.moe = MoELayer(config)
            self.moe_norm = RMSNorm(config.hidden_size, config.layer_norm_eps)
        
        self.dropout = nn.Dropout(config.hidden_dropout)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        
        # Attention
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states, present = self.attention(
            hidden_states, attention_mask, past_key_value, use_cache
        )
        hidden_states = residual + self.dropout(hidden_states)
        
        # MoE (if enabled)
        if self.use_moe:
            residual = hidden_states
            hidden_states = self.moe_norm(hidden_states)
            hidden_states = self.moe(hidden_states)
            hidden_states = residual + self.dropout(hidden_states)
        
        # FFN
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + self.dropout(hidden_states)
        
        return hidden_states, present


# ============================================================
# Transformer Model
# ============================================================

class ACITransformer(nn.Module):
    """Transformer backbone for ACI Next."""
    
    def __init__(self, config: ACIConfig):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            ACITransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # Final norm
        self.norm = RMSNorm(config.hidden_size, config.layer_norm_eps)
        
        # Gradient checkpointing
        self.gradient_checkpointing = config.gradient_checkpointing
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        
        batch_size, seq_len = input_ids.shape
        
        # Compute past length if using cache
        past_len = 0
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = past_key_values[0][0].shape[2]
        
        # Handle attention mask
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len + past_len, device=input_ids.device)
        elif attention_mask.dim() == 2:
            # If 2D, pad if needed
            if attention_mask.shape[1] < seq_len + past_len:
                pad = torch.ones(batch_size, seq_len + past_len - attention_mask.shape[1], device=input_ids.device)
                attention_mask = torch.cat([pad, attention_mask], dim=1)
        elif attention_mask.dim() == 4:
            # Already 4D, assume correct shape
            pass
        else:
            raise ValueError(f"attention_mask must be 2D or 4D, got {attention_mask.dim()}D")
        
        # Causal mask: query_len x key_len
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len + past_len, device=input_ids.device, dtype=torch.bool),
            diagonal=1 + past_len
        )
        
        # Expand to 4D for broadcasting
        if attention_mask.dim() == 2:
            attention_mask = attention_mask[:, None, None, :]  # [B, 1, 1, key_len]
        # If 4D, assume already correct
        
        # Apply causal mask
        attention_mask = attention_mask * (~causal_mask)[None, None, :, :]
        attention_mask = attention_mask.to(torch.float32)
        attention_mask = (1.0 - attention_mask) * -10000.0
        
        # Embeddings
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.dropout(hidden_states)
        
        # Transformer layers
        presents = []
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values else None
            
            if self.gradient_checkpointing and self.training:
                hidden_states, present = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    past_kv,
                    use_cache,
                    use_reentrant=False,
                )
            else:
                hidden_states, present = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    past_key_value=past_kv,
                    use_cache=use_cache,
                )
            
            if use_cache:
                presents.append(present)
        
        hidden_states = self.norm(hidden_states)
        
        return hidden_states, presents if use_cache else None


@dataclass
class TransformerOutput:
    last_hidden_state: torch.Tensor
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None