"""
Curriculum learning data pipeline for ACI Next v2.

Stage 1: Micro comprehension (1-5 lines)
Stage 2: Structure understanding (paragraphs, documents, code)
Stage 3: Combined reasoning (math, logic, science, code)
Stage 4: Cognitive integration (memory, planning, metacognition)
Stage 5: Integrated autonomy (internal reasoning, planning, self-correction)
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import json


@dataclass
class CurriculumStage:
    """A single curriculum training stage."""
    stage: int
    name: str
    description: str
    max_sequence_length: int
    datasets: List[str]
    task_types: List[str]
    steps: int
    batch_size: int
    learning_rate: float
    cognitive_focus: List[str]
    json_output_required: bool
    min_lines: int
    max_lines: int


@dataclass
class CurriculumConfig:
    """Full curriculum configuration loaded from configs/curriculum.json."""
    version: str
    stages: List[CurriculumStage]
    progression_rules: Dict[str, Any]
    output_contract: Dict[str, Any]

    @classmethod
    def from_json(cls, path: str) -> "CurriculumConfig":
        _path = Path(path)
        # Try as-is (relative to CWD), then relative to project root
        if not _path.exists():
            _project_root = Path(__file__).resolve().parents[2]
            _alt = _project_root / path
            if _alt.exists():
                _path = _alt
        with open(_path, "r") as f:
            data = json.load(f)
        stages = [
            CurriculumStage(
                stage=s["stage"],
                name=s["name"],
                description=s["description"],
                max_sequence_length=s["max_sequence_length"],
                datasets=s["datasets"],
                task_types=s["task_types"],
                steps=s["steps"],
                batch_size=s["batch_size"],
                learning_rate=s["learning_rate"],
                cognitive_focus=s["cognitive_focus"],
                json_output_required=s["json_output_required"],
                min_lines=s.get("min_lines", 1),
                max_lines=s.get("max_lines", 500),
            )
            for s in data["stages"]
        ]
        return cls(
            version=data["version"],
            stages=stages,
            progression_rules=data["progression_rules"],
            output_contract=data["output_contract"],
        )

    def get_stage(self, stage_num: int) -> Optional[CurriculumStage]:
        for s in self.stages:
            if s.stage == stage_num:
                return s
        return None


def create_curriculum_schedule(
    curriculum_path: str = "configs/curriculum.json",
) -> CurriculumConfig:
    """Load the curriculum schedule from JSON."""
    return CurriculumConfig.from_json(curriculum_path)
