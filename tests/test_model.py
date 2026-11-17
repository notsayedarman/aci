"""Tests for ACI model architecture."""
import sys
sys.path.insert(0, "src")

import torch
from aci.model import ACIModel, ACIConfig, get_config, get_t4_config
from transformers import AutoTokenizer


def test_config_creation():
    """Test that config presets create valid configs."""
    for preset in ["tiny", "small", "base", "t4"]:
        cfg = get_config(preset)
        assert cfg.hidden_size > 0
        assert cfg.num_layers > 0
        assert cfg.num_heads > 0
        assert cfg.vocab_size > 0


def test_t4_config():
    """Test T4-specific config."""
    cfg = get_t4_config()
    assert cfg.device == "cuda"
    assert cfg.bf16 is True
    assert cfg.gradient_checkpointing is True


def test_model_creation():
    """Test model instantiation and parameter count."""
    cfg = get_config("tiny")
    cfg.device = "cpu"
    cfg.json_output = True
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    cfg.vocab_size = tokenizer.vocab_size

    model = ACIModel(cfg)
    params = model.get_num_params()
    assert params > 0
    assert params < 100e6  # tiny model should be small


def test_forward_pass():
    """Test forward pass produces valid output."""
    cfg = get_config("tiny")
    cfg.device = "cpu"
    cfg.json_output = True
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    cfg.vocab_size = tokenizer.vocab_size

    model = ACIModel(cfg)
    model.eval()

    input_ids = tokenizer.encode("Hello world", return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids, labels=input_ids)

    assert out.loss is not None
    assert out.logits is not None
    assert out.loss.item() > 0


def test_cognitive_losses():
    """Test that cognitive losses are computed."""
    cfg = get_config("tiny")
    cfg.device = "cpu"
    cfg.json_output = True
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    cfg.vocab_size = tokenizer.vocab_size

    model = ACIModel(cfg)
    model.eval()

    input_ids = tokenizer.encode("Hello world", return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids, labels=input_ids)

    assert out.cognitive_losses is not None
    assert "cognitive_lm" in out.cognitive_losses
    assert "halt" in out.cognitive_losses


def test_json_output_contract():
    """Test think() returns JSON contract with all required fields."""
    cfg = get_config("tiny")
    cfg.device = "cpu"
    cfg.json_output = True
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    cfg.vocab_size = tokenizer.vocab_size

    model = ACIModel(cfg)
    model.eval()

    result = model.think("Hello", tokenizer, max_new_tokens=10)

    required_fields = [
        "thought", "reasoning_trace", "confidence", "uncertainty",
        "actions", "skills_used", "output", "next_step", "halt",
    ]
    for field in required_fields:
        assert field in result, f"Missing field: {field}"

    assert isinstance(result["confidence"], float)
    assert isinstance(result["uncertainty"], float)
    assert isinstance(result["halt"], bool)


def test_soul_loading():
    """Test that soul.md is loaded into config."""
    cfg = get_config("tiny")
    assert cfg.soul_text is not None
    assert "ACI Next" in cfg.soul_text


if __name__ == "__main__":
    test_config_creation()
    test_t4_config()
    test_model_creation()
    test_forward_pass()
    test_cognitive_losses()
    test_json_output_contract()
    test_soul_loading()
    print("All tests passed!")
