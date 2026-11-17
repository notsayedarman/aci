#!/usr/bin/env python3
"""
ACI Next v2 — Inference Script.

Generates JSON-structured responses using the integrated cognitive pipeline:
thought, reasoning_trace, confidence, uncertainty, actions, skills_used,
output, next_step, halt.

Pure model inference — no external agent/harness. soul.md persona loaded
automatically.
"""
import argparse
import sys
import json

import torch
from aci.model import ACIModel, ACIConfig
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="ACI Next v2 Inference")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--prompt", type=str, default="Hello, how can you help me today?",
        help="Input prompt",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=200,
        help="Max tokens to generate",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top-k", type=int, default=50,
        help="Top-k sampling",
    )
    parser.add_argument(
        "--top-p", type=float, default=0.95,
        help="Top-p sampling",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Config JSON (overrides checkpoint config)",
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Run interactive mode",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    # Load config
    if args.config:
        with open(args.config, "r") as f:
            config = ACIConfig(**json.load(f))
    else:
        config = checkpoint.get("config")
        if config is None:
            raise ValueError("No config found in checkpoint. Provide --config argument.")

    config.device = args.device

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config.vocab_size = tokenizer.vocab_size

    # Model
    model = ACIModel(config)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)
    model.eval()

    print(f"Model loaded. Parameters: {model.get_num_params() / 1e6:.2f}M")
    print(f"JSON output: {config.json_output}")

    def respond(prompt: str):
        result = model.think(
            prompt=prompt,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    if args.interactive:
        print("\nACI Next v2 Interactive Mode (type 'quit' to exit)")
        print("=" * 60)
        while True:
            try:
                prompt = input("\n> ").strip()
                if prompt.lower() in ("quit", "exit", "q"):
                    break
                if not prompt:
                    continue
                respond(prompt)
            except KeyboardInterrupt:
                break
        print("\nGoodbye!")
    else:
        respond(args.prompt)


if __name__ == "__main__":
    main()
