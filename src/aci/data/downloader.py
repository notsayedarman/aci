"""
Dataset downloader for ACI Next v2.

Downloads curated datasets from Hugging Face for each curriculum stage,
with focus on cognitive abilities: reasoning, memory, metacognition,
planning, generation, and tool use.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import os

# Try to import datasets; fall back gracefully if not installed
try:
    from datasets import load_dataset
    _HF_AVAILABLE = True
except Exception:
    _HF_AVAILABLE = False


# Dataset selections per cognitive capability, chosen to complement
# the existing manifest (which is heavy on GOEMOTIONS / personality).
# All are commercially usable (Apache-2.0, MIT, CC0, CC-BY).
DATASET_SELECTION: Dict[str, List[Dict[str, Any]]] = {
    "stage_1_micro_comprehension": [
        {
            "name": "openassistant/oasst1",
            "config": "default",
            "split": "train",
            "task": "simple_qa",
            "capability": "information_processing",
            "license": "Apache-2.0",
            "max_records": 50000,
            "description": "Multi-turn conversation for simple QA patterns.",
        },
        {
            "name": "stingning/ultrachat",
            "config": "default",
            "split": "train",
            "task": "instruction_following",
            "capability": "information_processing",
            "license": "Apache-2.0",
            "max_records": 50000,
            "description": "Multi-turn dialogues for instruction following.",
        },
    ],
    "stage_2_structure_understanding": [
        {
            "name": "allenai/ai2_arc",
            "config": "ARC-Easy",
            "split": "train",
            "task": "multiple_choice",
            "capability": "reasoning",
            "license": "Apache-2.0",
            "max_records": 5000,
            "description": "Science multiple-choice questions for document structure.",
        },
        {
            "name": "garage-bAInd/Open-Platypus",
            "config": "default",
            "split": "train",
            "task": "code_comprehension",
            "capability": "information_processing",
            "license": "Apache-2.0",
            "max_records": 10000,
            "description": "STEM QA for structured code/science understanding.",
        },
    ],
    "stage_3_combined_reasoning": [
        {
            "name": "openai/gsm8k",
            "config": "main",
            "split": "train",
            "task": "math_reasoning",
            "capability": "reasoning",
            "license": "MIT",
            "max_records": 8000,
            "description": "Grade-school math with step-by-step reasoning.",
        },
        {
            "name": "WizardLM/WizardLM_evol_instruct_70k",
            "config": "default",
            "split": "train",
            "task": "complex_instruction",
            "capability": "reasoning",
            "license": "Apache-2.0",
            "max_records": 30000,
            "description": "Evolved complex instructions for reasoning.",
        },
        {
            "name": "sahil2801/CodeAlpaca-20k",
            "config": "default",
            "split": "train",
            "task": "code_generation",
            "capability": "generation",
            "license": "Apache-2.0",
            "max_records": 15000,
            "description": "Code instruction pairs for generation.",
        },
        {
            "name": "WizardLM/WizardLM_evol_instruct_V2_196k",
            "config": "default",
            "split": "train",
            "task": "complex_instruction",
            "capability": "reasoning",
            "license": "Apache-2.0",
            "max_records": 50000,
            "description": "WizardLM V2 evolved instructions for advanced reasoning.",
        },
    ],
    "stage_4_cognitive_integration": [
        {
            "name": "stingning/ultrachat",
            "config": "default",
            "split": "train",
            "task": "conversation",
            "capability": "metacognition",
            "license": "Apache-2.0",
            "max_records": 30000,
            "description": "Multi-turn dialogue for metacognitive integration.",
        },
        {
            "name": "deepmind/narrativeqa",
            "config": "default",
            "split": "train",
            "task": "memory_qa",
            "capability": "memory",
            "license": "Apache-2.0",
            "max_records": 5000,
            "description": "Long-context reading comprehension for memory.",
        },
        {
            "name": "garage-bAInd/Open-Platypus",
            "config": "default",
            "split": "train",
            "task": "reasoning",
            "capability": "planning",
            "license": "Apache-2.0",
            "max_records": 10000,
            "description": "STEM reasoning for cognitive integration.",
        },
        {
            "name": "openassistant/oasst1",
            "config": "default",
            "split": "train",
            "task": "self_correction",
            "capability": "metacognition",
            "license": "Apache-2.0",
            "max_records": 20000,
            "description": "Human-ranked conversations for self-correction.",
        },
    ],
    "stage_5_integrated_autonomy": [
        {
            "name": "stingning/ultrachat",
            "config": "default",
            "split": "train",
            "task": "autonomous_inference",
            "capability": "planning",
            "license": "Apache-2.0",
            "max_records": 30000,
            "description": "Multi-turn dialogue for autonomous reasoning.",
        },
        {
            "name": "deepmind/narrativeqa",
            "config": "default",
            "split": "train",
            "task": "memory_qa",
            "capability": "memory",
            "license": "Apache-2.0",
            "max_records": 5000,
            "description": "Long-context QA for integrated autonomy.",
        },
        {
            "name": "openassistant/oasst1",
            "config": "default",
            "split": "train",
            "task": "reasoning",
            "capability": "metacognition",
            "license": "Apache-2.0",
            "max_records": 20000,
            "description": "Conversation for self-directed inference.",
        },
        {
            "name": "garage-bAInd/Open-Platypus",
            "config": "default",
            "split": "train",
            "task": "complex_instruction",
            "capability": "generation",
            "license": "Apache-2.0",
            "max_records": 10000,
            "description": "STEM QA for integrated autonomy.",
        },
    ],
}


def list_available_datasets() -> Dict[str, List[Dict[str, Any]]]:
    """Return the curated dataset selection by stage."""
    return DATASET_SELECTION


def download_stage_datasets(
    stage: int,
    output_dir: str = "datasets/raw",
    max_records_per_dataset: Optional[int] = None,
) -> List[str]:
    """
    Download datasets for a given curriculum stage.
    Returns list of local file paths.
    """
    if not _HF_AVAILABLE:
        raise RuntimeError(
            "Hugging Face `datasets` library not installed. "
            "Install with: pip install datasets"
        )

    stage_key = f"stage_{stage}"
    # Map stage number to selection key
    key_map = {
        1: "stage_1_micro_comprehension",
        2: "stage_2_structure_understanding",
        3: "stage_3_combined_reasoning",
        4: "stage_4_cognitive_integration",
        5: "stage_5_integrated_autonomy",
    }
    key = key_map.get(stage)
    if key is None:
        raise ValueError(f"Unknown stage: {stage}")

    datasets = DATASET_SELECTION.get(key, [])
    out_dir = Path(output_dir) / f"stage_{stage}"
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded: List[str] = []

    for ds in datasets:
        limit = max_records_per_dataset or ds.get("max_records", 10000)
        try:
            print(f"Downloading {ds['name']} (split={ds['split']}, max={limit})...")
            dataset = load_dataset(
                ds["name"],
                ds.get("config"),
                split=ds["split"],
            )
            # Limit records
            if len(dataset) > limit:
                dataset = dataset.select(range(limit))

            # Save as JSONL
            out_file = out_dir / f"{ds['name'].replace('/', '__')}.jsonl"
            with open(out_file, "w", encoding="utf-8") as f:
                for i in range(len(dataset)):
                    record = dataset[i]
                    # Add capability + stage metadata
                    record["_capability"] = ds["capability"]
                    record["_stage"] = stage
                    record["_task"] = ds["task"]
                    record["_source"] = ds["name"]
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            downloaded.append(str(out_file))
            print(f"  Saved {len(dataset)} records to {out_file}")
        except Exception as exc:
            print(f"  Failed to download {ds['name']}: {exc}")

    return downloaded


def download_all_stages(
    output_dir: str = "datasets/raw",
    max_records_per_dataset: Optional[int] = None,
) -> Dict[int, List[str]]:
    """Download datasets for all 5 curriculum stages in order."""
    results: Dict[int, List[str]] = {}
    for stage in range(1, 6):
        print(f"\n=== Downloading Stage {stage} datasets ===")
        results[stage] = download_stage_datasets(
            stage, output_dir, max_records_per_dataset
        )
    return combined_manifest(results, output_dir)


def combined_manifest(
    results: Dict[int, List[str]],
    output_dir: str,
) -> Dict[int, List[str]]:
    """Write a combined manifest of all downloaded datasets."""
    manifest = {
        "version": "2.0",
        "stages": {},
    }
    for stage, files in results.items():
        manifest["stages"][f"stage_{stage}"] = {
            "files": files,
            "count": len(files),
        }

    manifest_path = Path(output_dir) / "curriculum_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")
    return results
