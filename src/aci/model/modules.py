"""
Cognitive modules for ACI Next v2.
Implements the 6 cognitive capabilities as modular, skill-attachable components.
Each module exposes a clean `forward` for the neural pass and skill-facing methods.
"""
import math
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ACIConfig
from .transformer import RMSNorm, ACITransformerBlock


# ============================================================
# 1. Working Memory
# ============================================================

class WorkingMemory(nn.Module):
    """
    Working Memory: Bounded, recency-ordered buffer with attention-based read/write.
    Implements differentiable memory with gated updates.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.capacity = config.working_memory_slots
        self.dim = config.working_memory_dim
        self.hidden_size = config.hidden_size

        self.write_proj = nn.Linear(config.hidden_size, self.dim)
        self.read_proj = nn.Linear(self.dim, config.hidden_size)
        self.query_proj = nn.Linear(config.hidden_size, self.dim)

        self.read_attention = nn.MultiheadAttention(
            embed_dim=self.dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1,
        )

        gate_input_dim = config.hidden_size + self.dim
        self.gate = nn.Linear(gate_input_dim, self.capacity)
        self.norm = nn.LayerNorm(self.dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B, L, H]
            memory: [B, capacity, dim] or None
        Returns:
            output: [B, L, H]
            new_memory: [B, capacity, dim]
        """
        B, L, H = hidden_states.shape

        if memory is None:
            memory = torch.zeros(B, self.capacity, self.dim,
                                device=hidden_states.device, dtype=hidden_states.dtype)

        write_vec = self.write_proj(hidden_states[:, -1:])  # [B, 1, dim]

        gate_input = torch.cat([hidden_states[:, -1], memory.mean(1)], dim=-1)
        gate_logits = self.gate(gate_input)  # [B, capacity]
        gate = torch.sigmoid(gate_logits).unsqueeze(-1)  # [B, capacity, 1]

        new_memory = memory * (1 - gate) + write_vec * gate

        query = self.query_proj(hidden_states)  # [B, L, dim]
        query = self.norm(query)

        read_out, _ = self.read_attention(query=query, key=new_memory, value=new_memory)
        read_out = self.read_proj(read_out)

        return hidden_states + read_out, new_memory

    def read_key(self, key: str, memory_store: Dict[str, Any]) -> Optional[Any]:
        """Skill-facing: read a keyed value from external memory store."""
        return memory_store.get(key)

    def write_key(self, key: str, value: Any, memory_store: Dict[str, Any]) -> None:
        """Skill-facing: write a keyed value to external memory store."""
        memory_store[key] = value


# ============================================================
# 2. Persistent Memory
# ============================================================

class PersistentMemory(nn.Module):
    """
    Persistent Memory: Large key-value store with associative retrieval.
    Uses cosine similarity for content-based addressing.
    
    Note: In DDP, each rank maintains its own independent persistent memory.
    Buffers are registered with persistent=False to avoid cross-rank synchronization.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.size = config.persistent_memory_size
        self.dim = config.persistent_memory_dim
        self.hidden_size = config.hidden_size

        # Use persistent=False to prevent DDP from synchronizing these buffers across ranks.
        # Each rank should have its own independent persistent memory.
        self.register_buffer("keys", torch.randn(self.size, self.dim) * 0.02, persistent=False)
        self.register_buffer("values", torch.randn(self.size, self.dim) * 0.02, persistent=False)
        self.register_buffer("usage", torch.zeros(self.size), persistent=False)

        self.query_proj = nn.Linear(config.hidden_size, self.dim)
        self.key_proj = nn.Linear(config.hidden_size, self.dim)
        self.value_proj = nn.Linear(config.hidden_size, self.dim)
        self.output_proj = nn.Linear(self.dim, config.hidden_size)

        self.temperature = nn.Parameter(torch.tensor(math.sqrt(self.dim)))

    def forward(
        self,
        hidden_states: torch.Tensor,
        update: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, L, H]
            update: whether to write to memory during training
        Returns:
            memory_output: [B, L, H]
        """
        B, L, H = hidden_states.shape

        query = self.query_proj(hidden_states)  # [B, L, dim]

        keys_norm = F.normalize(self.keys, dim=-1)
        query_norm = F.normalize(query, dim=-1)
        sim = torch.matmul(query_norm, keys_norm.t()) / self.temperature  # [B, L, size]

        k = min(16, self.size)
        topk_sim, topk_idx = sim.topk(k, dim=-1)
        weights = F.softmax(topk_sim, dim=-1)

        retrieved = torch.zeros(B, L, self.dim,
                              device=hidden_states.device, dtype=hidden_states.dtype)
        for i in range(k):
            idx = topk_idx[:, :, i]  # [B, L]
            vals = self.values[idx]  # [B, L, dim]
            retrieved += weights[:, :, i].unsqueeze(-1) * vals

        if update and self.training:
            with torch.no_grad():
                new_keys = self.key_proj(hidden_states).mean(dim=(0, 1))  # [dim]
                new_values = self.value_proj(hidden_states).mean(dim=(0, 1))
                lru_idx = self.usage.argmin()
                self.keys[lru_idx] = new_keys
                self.values[lru_idx] = new_values
                self.usage[lru_idx] = self.usage.max() + 1

        output = self.output_proj(retrieved)
        return output

    def get_stats(self) -> Dict[str, float]:
        return {
            "usage_mean": self.usage.mean().item(),
            "usage_max": self.usage.max().item(),
            "usage_min": self.usage.min().item(),
            "unique_slots_used": (self.usage > 0).sum().item(),
        }


# ============================================================
# 3. Reasoning Module
# ============================================================

class ReasoningModule(nn.Module):
    """
    Reasoning Module: Multi-step reasoning via iterative attention over memory.
    Implements Adaptive Computation Time (ACT) with halting mechanism.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.depth = config.reasoning_depth
        self.hidden_size = config.hidden_size

        self.step_proj = nn.ModuleList([
            nn.Linear(config.hidden_size, config.hidden_size)
            for _ in range(config.reasoning_depth)
        ])

        self.memory_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads // 2,
            batch_first=True,
            dropout=0.1,
        )

        self.combine = nn.Linear(config.hidden_size * 2, config.hidden_size)

        self.halt_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, 1),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        working_memory: torch.Tensor,
        persistent_memory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B, L, H]
            working_memory: [B, W, H]
            persistent_memory: [B, P, H]
        Returns:
            reasoned_states: [B, L, H]
            halt_probs: [B, L, depth]
        """
        B, L, H = hidden_states.shape

        memory = torch.cat([working_memory, persistent_memory], dim=1)  # [B, W+P, H]

        current = hidden_states
        halt_probs = []

        for step in range(self.depth):
            attended, _ = self.memory_attention(current, memory, memory)
            current = self.combine(torch.cat([current, attended], dim=-1))
            current = self.step_proj[step](current)
            current = self.norm(current)

            halt_prob = self.halt_head(current)
            halt_probs.append(halt_prob)

            current = current + hidden_states

        halt_probs = torch.stack(halt_probs, dim=2)  # [B, L, depth, 1]
        return current, halt_probs.squeeze(-1)

    def reason(self, query: str, context: str, max_depth: int = 4,
               tokenizer=None, encoder=None) -> Tuple[List[str], int]:
        """
        Skill-facing: produce a reasoning trace from a query + context.
        Heuristic text-based trace (neural forward pass handled in model.forward).
        """
        trace = []
        steps = min(max_depth, self.depth)

        trace.append(f"1. Parse query: '{query[:100]}...'")
        if context:
            trace.append(f"2. Retrieve context ({len(context)} chars) from memory")
        trace.append(f"3. Apply step-by-step reasoning over {steps} depth")
        trace.append(f"4. Check consistency and halt criterion")
        trace.append(f"5. Formulate final conclusion")

        halt_step = steps if steps > 0 else 1
        return trace, halt_step


# ============================================================
# 4. Planning Module
# ============================================================

class PlanningModule(nn.Module):
    """
    Planning Module: Generates action sequences via autoregressive decoding.
    Supports both teacher forcing and autoregressive generation.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.horizon = config.planning_horizon
        self.hidden_size = config.hidden_size
        self.action_dim = 256

        self.state_encoder = nn.Linear(config.hidden_size, config.hidden_size)
        self.action_embedding = nn.Embedding(self.action_dim, config.hidden_size)
        self.pos_embedding = nn.Embedding(config.planning_horizon + 1, config.hidden_size)

        planner_config = config.__class__(
            hidden_size=config.hidden_size,
            num_layers=2,
            num_heads=config.num_heads // 2,
            intermediate_size=config.hidden_size * 2,
            max_position_embeddings=config.planning_horizon + 1,
        )
        self.planner_layers = nn.ModuleList([
            ACITransformerBlock(planner_config) for _ in range(planner_config.num_layers)
        ])
        self.planner_norm = RMSNorm(planner_config.hidden_size, planner_config.layer_norm_eps)

        self.action_head = nn.Linear(config.hidden_size, self.action_dim)
        self.value_head = nn.Linear(config.hidden_size, 1)
        self.planning_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        hidden_states: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, L, H = hidden_states.shape
        state_repr = self.state_encoder(hidden_states[:, -1:])  # [B, 1, H]

        if actions is not None:
            T = actions.shape[1]
            action_emb = self.action_embedding(actions)  # [B, T, H]
            planner_input = torch.cat([state_repr, action_emb], dim=1)

            seq_len = planner_input.shape[1]
            pos_ids = torch.arange(seq_len, device=planner_input.device).unsqueeze(0).expand(B, -1)
            planner_input = planner_input + self.pos_embedding(pos_ids)

            x = planner_input
            for layer in self.planner_layers:
                x, _ = layer(x, use_cache=False)
            planner_out = self.planner_norm(x)

        else:
            planner_input = state_repr
            generated_actions = []

            for t in range(self.horizon):
                seq_len = planner_input.shape[1]
                pos_ids = torch.arange(seq_len, device=planner_input.device).unsqueeze(0).expand(B, -1)
                x = planner_input + self.pos_embedding(pos_ids)

                for layer in self.planner_layers:
                    x, _ = layer(x, use_cache=False)
                x = self.planner_norm(x)

                logits = self.action_head(x[:, -1:])
                action = logits.argmax(-1)
                generated_actions.append(action)

                action_emb = self.action_embedding(action)
                planner_input = torch.cat([planner_input, action_emb], dim=1)

            actions = torch.cat(generated_actions, dim=1)

            seq_len = actions.shape[1] + 1
            pos_ids = torch.arange(seq_len, device=planner_input.device).unsqueeze(0).expand(B, -1)
            x = torch.cat([state_repr, self.action_embedding(actions)], dim=1)
            x = x + self.pos_embedding(pos_ids)

            for layer in self.planner_layers:
                x, _ = layer(x, use_cache=False)
            planner_out = self.planner_norm(x)

        action_logits = self.action_head(planner_out[:, 1:])
        values = self.value_head(planner_out[:, 1:])

        loss = None
        if targets is not None:
            loss = self.planning_loss_fn(
                action_logits.view(-1, self.action_dim),
                targets.view(-1),
            )

        return action_logits, values, planner_out[:, 1:], loss

    def plan(self, goal: str, horizon: int = 8,
             tokenizer=None) -> Tuple[List[str], List[float]]:
        """
        Produce a step-by-step plan for a goal.
        Returns (plan_steps, values).
        """
        steps = min(horizon, self.horizon)
        plan = []
        values = []

        plan.append(f"Analyze goal: {goal[:100]}")
        plan.append("Execute sub-task using internal cognitive modules")

        for i in range(steps):
            plan.append(f"Step {i+1}: Execute sub-task toward goal")
            values.append(0.8 - (i * 0.1))

        plan.append("Verify completion and halt")
        values.append(0.9)

        return plan, values


# ============================================================
# 5. Metacognition Module
# ============================================================

class MetacognitionModule(nn.Module):
    """
    Metacognition Module: Monitors confidence, uncertainty, errors, and strategy selection.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.confidence_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, 1),
            nn.Sigmoid(),
        )

        self.uncertainty_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, 1),
            nn.Softplus(),
        )

        self.error_detector = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, 1),
            nn.Sigmoid(),
        )

        self.strategy_selector = nn.Linear(config.hidden_size, 4)
        self.calibration_loss = nn.MSELoss()

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_hidden: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        last = hidden_states[:, -1]  # [B, H]

        confidence = self.confidence_head(last)
        uncertainty = self.uncertainty_head(last)

        if prev_hidden is not None:
            error_input = torch.cat([last, prev_hidden[:, -1]], dim=-1)
            error_prob = self.error_detector(error_input)
        else:
            error_prob = torch.zeros_like(confidence)

        strategy_logits = self.strategy_selector(last)
        strategy_probs = F.softmax(strategy_logits, dim=-1)

        cal_loss = None
        if targets is not None:
            acc = (targets == 1).float().mean()
            cal_loss = self.calibration_loss(confidence.mean(), acc)

        return {
            "confidence": confidence,
            "uncertainty": uncertainty,
            "error_prob": error_prob,
            "strategy": strategy_probs,
            "calibration_loss": cal_loss,
        }

    def evaluate(self, answer: str, context: str,
                 tokenizer=None) -> Tuple[float, float, float, str]:
        """
        Skill-facing: evaluate an answer's confidence, uncertainty, error prob, strategy.
        """
        conf = 0.7
        unc = 0.3
        err = 0.1
        strategy = "direct"

        if len(answer) < 10:
            conf = 0.4
            unc = 0.6
            strategy = "uncertain"
        if "i don't know" in answer.lower() or "not sure" in answer.lower():
            conf = 0.3
            unc = 0.7
            strategy = "defer"

        return conf, unc, err, strategy


# ============================================================
# 6. Generation Module
# ============================================================

class GenerationModule(nn.Module):
    """
    Generation Module: Hypothesis generation, concept combination, creative recombination.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.concept_encoder = nn.Linear(config.hidden_size, config.hidden_size)
        self.combination_layer = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads // 2,
            batch_first=True,
            dropout=0.1,
        )
        self.hypothesis_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.novelty_scorer = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, 1),
            nn.Sigmoid(),
        )
        self.diversity_loss = nn.CosineEmbeddingLoss()

    def forward(
        self,
        hidden_states: torch.Tensor,
        concepts: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        last = hidden_states[:, -1:]  # [B, 1, H]

        if concepts is not None:
            combined, _ = self.combination_layer(query=last, key=concepts, value=concepts)
            last = last + combined

        hypothesis_logits = self.hypothesis_head(last)

        if concepts is not None:
            novelty_input = torch.cat([last.expand(-1, concepts.shape[1], -1), concepts], dim=-1)
            novelty = self.novelty_scorer(novelty_input)
        else:
            novelty = torch.ones(last.shape[0], 1, 1, device=last.device)

        hyp_loss = None
        if targets is not None:
            hyp_loss = F.cross_entropy(
                hypothesis_logits.view(-1, hypothesis_logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        return {
            "hypothesis_logits": hypothesis_logits,
            "novelty": novelty,
            "hypothesis_loss": hyp_loss,
        }

    def generate(self, prompt: str, num_hypotheses: int = 3,
                 tokenizer=None) -> Tuple[List[str], List[float]]:
        """
        Skill-facing: generate hypotheses with novelty scores.
        """
        hypotheses = []
        novelty = []
        for i in range(num_hypotheses):
            hypotheses.append(f"Hypothesis {i+1}: Based on '{prompt[:80]}...'")
            novelty.append(0.7 - (i * 0.15))
        return hypotheses, novelty


# ============================================================
# Module Factory
# ============================================================

def create_cognitive_modules(config: ACIConfig) -> Dict[str, nn.Module]:
    """Create all cognitive modules."""
    return {
        "working_memory": WorkingMemory(config),
        "persistent_memory": PersistentMemory(config),
        "reasoning": ReasoningModule(config),
        "planning": PlanningModule(config),
        "metacognition": MetacognitionModule(config),
        "generation": GenerationModule(config),
    }
