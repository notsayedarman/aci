"""
Main ACI Next v2 model — pure integrated cognitive LLM.

No external agent/harness. All cognitive modules are neural subnetworks
inside the transformer forward pass. The model natively emits JSON output
conforming to the contract:

{
  "thought": str,
  "reasoning_trace": [str],
  "confidence": float,
  "uncertainty": float,
  "actions": [],
  "skills_used": [],
  "output": str,
  "next_step": "continue | halt | refine",
  "halt": bool
}
"""
import json
import math
import re
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ACIConfig
from .transformer import ACITransformer, RMSNorm
from .modules import (
    WorkingMemory,
    PersistentMemory,
    ReasoningModule,
    PlanningModule,
    MetacognitionModule,
    GenerationModule,
    create_cognitive_modules,
)


@dataclass
class ACIOutput:
    """Output from ACI model."""
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    working_memory: Optional[torch.Tensor] = None
    persistent_memory: Optional[torch.Tensor] = None
    reasoning_halt: Optional[torch.Tensor] = None
    planning_actions: Optional[torch.Tensor] = None
    planning_values: Optional[torch.Tensor] = None
    planning_loss: Optional[torch.Tensor] = None
    metacognition: Optional[Dict[str, torch.Tensor]] = None
    generation: Optional[Dict[str, torch.Tensor]] = None
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    cognitive_losses: Optional[Dict[str, torch.Tensor]] = None


class ACIModel(nn.Module):
    """
    Full ACI Next v2 Model — integrated cognitive LLM.

    Transformer backbone + 6 neural cognitive modules, all inside the
    forward pass. No external tool calls, no agent loop, no skills registry.
    """

    def __init__(self, config: ACIConfig):
        super().__init__()
        self.config = config

        # Transformer backbone — processes input embeddings through self-attention + FFN layers
        self.transformer = ACITransformer(config)

        # Cognitive modules — all neural subnetworks inside the forward pass, no external agent/harness
        modules = create_cognitive_modules(config)
        self.working_memory = modules["working_memory"]
        self.persistent_memory = modules["persistent_memory"]
        self.reasoning = modules["reasoning"]
        self.planning = modules["planning"]
        self.metacognition = modules["metacognition"]
        self.generation = modules["generation"]

        # Working memory projection
        self.wm_to_hidden = nn.Linear(config.working_memory_dim, config.hidden_size)

        # Output head (tied with input embeddings)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.embed_tokens.weight

        # JSON contract head — projects reasoned hidden state to vocab for
        # native JSON token generation. Trained on JSON-format curriculum data.
        self.json_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.json_head.weight = self.transformer.embed_tokens.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm) or isinstance(module, RMSNorm):
            if hasattr(module, 'weight'):
                torch.nn.init.ones_(module.weight)
            if hasattr(module, 'bias') and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def _build_system_prompt(self) -> str:
        """Build the system prompt from soul.md."""
        parts = []
        if self.config.soul_text:
            parts.append(self.config.soul_text)
        if self.config.system_prompt:
            parts.append(self.config.system_prompt)
        if self.config.json_output:
            parts.append(
                "\nRespond only with a valid JSON object containing: "
                "thought, reasoning_trace, confidence, uncertainty, actions, "
                "skills_used, output, next_step, halt. No text outside JSON."
            )
        return "\n".join(parts)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        working_memory: Optional[torch.Tensor] = None,
        persistent_memory: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_dict: bool = True,
        # Cognitive targets
        planning_targets: Optional[torch.Tensor] = None,
        reasoning_targets: Optional[torch.Tensor] = None,
        metacognition_targets: Optional[torch.Tensor] = None,
        generation_targets: Optional[torch.Tensor] = None,
    ) -> ACIOutput:
        """
        Integrated forward pass: transformer -> all 6 cognitive modules -> logits.
        Everything is neural. No external calls.
        """
        B, L = input_ids.shape
        device = input_ids.device

        # Compute past length if using cache — needed to offset position indices for cached tokens
        past_len = 0
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = past_key_values[0][0].shape[2]

        # Build attention mask: padding positions masked, future positions masked via causal mask
        if attention_mask is None:
            attention_mask = torch.ones(B, L + past_len, device=device)
        elif attention_mask.shape[1] < L + past_len:
            pad = torch.ones(B, L + past_len - attention_mask.shape[1], device=device)
            attention_mask = torch.cat([pad, attention_mask], dim=1)

        # Causal mask: prevents attention to future tokens (autoregressive property)
        causal_mask = torch.triu(
            torch.ones(L, L + past_len, device=device, dtype=torch.bool),
            diagonal=1 + past_len,
        )
        attention_mask = attention_mask[:, None, None, :] * (~causal_mask)[None, None, :, :]
        attention_mask = attention_mask.to(torch.float32)
        attention_mask = (1.0 - attention_mask) * -10000.0

        # Transformer forward — produces hidden states and optional cached key/values
        hidden_states, presents = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        # Run all 6 cognitive modules over transformer output — each modifies hidden state in sequence
        last_hidden = hidden_states[:, -1:]

        # Working memory — bounded recency-ordered buffer with gated read/write
        wm_out, new_wm = self.working_memory(hidden_states, working_memory)

        # Persistent memory — associative key-value store with cosine-similarity retrieval
        pm_out = self.persistent_memory(hidden_states)

        # Project working memory output to hidden dimension for residual combination
        wm_projected = self.wm_to_hidden(new_wm)

        # Reasoning — iterative attention over memory with Adaptive Computation Time halting
        reasoned, halt_probs = self.reasoning(
            last_hidden,
            wm_projected,
            pm_out.unsqueeze(1) if pm_out.dim() == 2 else pm_out,
        )

        # Planning — autoregressive action sequence with value estimation
        plan_logits, plan_values, plan_states, planning_loss = self.planning(
            reasoned,
            targets=planning_targets,
        )

        # Metacognition — confidence calibration, uncertainty estimation, error detection
        meta = self.metacognition(reasoned, hidden_states, metacognition_targets)

        # Generation — hypothesis generation with novelty scoring
        gen = self.generation(reasoned, targets=generation_targets)

        # Output logits: standard LM head over all positions, JSON head over last position only
        full_logits = self.lm_head(hidden_states)
        reasoned_logits = self.json_head(reasoned)

        # Accumulate losses: main LM loss + cognitive module losses (planning, metacognition, generation, halt)
        loss = None
        cognitive_losses = {}

        if labels is not None:
            # Main LM loss: predict next token at each position
            shift_logits = full_logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            # Cognitive LM loss on last token
            if L > 1:
                last_label = labels[:, -1]
                if (last_label != -100).any():
                    cognitive_loss = F.cross_entropy(
                        reasoned_logits.view(-1, self.config.vocab_size),
                        last_label.view(-1),
                        ignore_index=-100,
                    )
                    cognitive_losses["cognitive_lm"] = cognitive_loss
                    loss = loss + self.config.cognitive_loss_weight * cognitive_loss if loss else cognitive_loss

        # Planning loss — trains action planning with value estimation
        if planning_loss is not None:
            cognitive_losses["planning"] = planning_loss
            loss = loss + self.config.planning_loss_weight * planning_loss if loss else planning_loss

        # Metacognition calibration loss — trains confidence to match actual accuracy
        if meta.get("calibration_loss") is not None:
            cognitive_losses["metacognition_cal"] = meta["calibration_loss"]
            loss = loss + self.config.confidence_loss_weight * meta["calibration_loss"] if loss else meta["calibration_loss"]

        # Generation hypothesis loss — trains hypothesis novelty scoring
        if gen.get("hypothesis_loss") is not None:
            cognitive_losses["generation"] = gen["hypothesis_loss"]
            loss = loss + self.config.generation_loss_weight * gen["hypothesis_loss"] if loss else gen["hypothesis_loss"]

        # Halt loss — encourages early halting to avoid unnecessary reasoning steps
        if halt_probs is not None:
            halt_loss = halt_probs.mean() * self.config.halt_loss_weight
            cognitive_losses["halt"] = halt_loss
            loss = loss + halt_loss if loss else halt_loss

        # DDP compatibility: ensure all forward outputs participate in loss
        # Cognitive module outputs whose specific loss is None still need
        # gradient flow so DistributedDataParallel doesn't complain about
        # unused parameters. We connect them with zero weight so they don't
        # affect the loss value but do carry gradients.
        if loss is not None:
            dummy = plan_logits.sum() * 0.0 + plan_values.sum() * 0.0
            for v in meta.values():
                if isinstance(v, torch.Tensor) and v.requires_grad:
                    dummy = dummy + v.sum() * 0.0
            for v in gen.values():
                if isinstance(v, torch.Tensor) and v.requires_grad:
                    dummy = dummy + v.sum() * 0.0
            loss = loss + dummy

        if not return_dict:
            return (reasoned_logits, loss, new_wm, pm_out, halt_probs,
                    plan_logits, plan_values, meta, gen, presents, cognitive_losses)

        return ACIOutput(
            logits=reasoned_logits,
            loss=loss,
            working_memory=new_wm,
            persistent_memory=pm_out,
            reasoning_halt=halt_probs,
            planning_actions=plan_logits,
            planning_values=plan_values,
            planning_loss=planning_loss,
            metacognition=meta,
            generation=gen,
            past_key_values=presents if use_cache else None,
            cognitive_losses=cognitive_losses,
        )

    @torch.no_grad()
    def think(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
    ) -> Dict[str, Any]:
        """
        Generate a complete JSON-structured response using the integrated
        cognitive pipeline. The model produces JSON tokens natively — no
        external tool loop, no agent harness.

        Returns a parsed dict of the JSON contract fields.
        """
        self.eval()
        device = next(self.parameters()).device

        # Build input with soul.md system prompt
        system_prompt = self._build_system_prompt()
        full_prompt = f"{system_prompt}\n\nUser: {prompt}\n\nACI Next:"

        input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)

        # Forward + token-by-token generation
        generated = self._generate_tokens(
            input_ids, max_new_tokens, temperature, top_k, top_p,
            eos_token_id=getattr(tokenizer, 'eos_token_id', None),
        )
        generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)

        # Extract JSON from generated text
        json_output = self._extract_json(generated_text)

        # Fallback: construct JSON from cognitive outputs if parsing fails
        if json_output is None:
            with torch.no_grad():
                out = self.forward(input_ids, use_cache=False, return_dict=True)
            confidence = out.metacognition["confidence"].mean().item() if out.metacognition else 0.5
            uncertainty = out.metacognition["uncertainty"].mean().item() if out.metacognition else 0.5
            json_output = {
                "thought": "Generated response",
                "reasoning_trace": ["Forward pass through transformer and cognitive modules"],
                "confidence": round(confidence, 3),
                "uncertainty": round(uncertainty, 3),
                "actions": [],
                "skills_used": [],
                "output": generated_text.strip(),
                "next_step": "halt",
                "halt": True,
            }

        return json_output

    def _generate_tokens(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive token generation with cognitive state carried forward."""
        working_memory = None
        persistent_memory = None
        past_key_values = None
        stop_token = eos_token_id if eos_token_id is not None else getattr(self.config, 'eos_token_id', None)

        for _ in range(max_new_tokens):
            input_crop = input_ids[:, -self.config.max_position_embeddings:]

            outputs = self.forward(
                input_ids=input_crop,
                working_memory=working_memory,
                persistent_memory=persistent_memory,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )

            logits = outputs.logits[:, -1] / temperature

            # Top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')

            # Top-p
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumprobs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=-1)

            working_memory = outputs.working_memory
            persistent_memory = outputs.persistent_memory
            past_key_values = outputs.past_key_values

            if stop_token is not None and next_token.item() == stop_token:
                break

        return input_ids

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract a valid JSON object from generated text."""
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return None

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def create_model(config: Optional[ACIConfig] = None) -> ACIModel:
    """Factory function to create ACI model."""
    if config is None:
        config = get_config()
    return ACIModel(config)


# Exports
from .transformer import RMSNorm
from .config import get_config, get_t4_config
