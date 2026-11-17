"""
Unified training record schema for ACI Next.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Literal
from enum import Enum
import uuid
import json


class Modality(str, Enum):
    """Supported data modalities."""
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    STRUCTURED = "structured"
    CODE = "code"


class TaskType(str, Enum):
    """Supported ML tasks."""
    INSTRUCTION_FOLLOWING = "instruction_following"
    CONVERSATION = "conversation"
    REASONING = "reasoning"
    MATHEMATICAL_REASONING = "mathematical_reasoning"
    CODE_GENERATION = "code_generation"
    QUESTION_ANSWERING = "question_answering"
    READING_COMPREHENSION = "reading_comprehension"
    CLASSIFICATION = "classification"
    MULTI_LABEL_CLASSIFICATION = "multi_label_classification"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    PERSONALITY_PREDICTION = "personality_prediction"
    EMOTION_CLASSIFICATION = "emotion_classification"
    LONG_CONTEXT_QA = "long_context_qa"
    TOOL_USE = "tool_use"
    PLANNING = "planning"
    RETRIEVAL = "retrieval"


class Split(str, Enum):
    """Dataset splits."""
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    UNLABELED = "unlabeled"


@dataclass
class RecordMetadata:
    """Metadata for a training record."""
    license: str
    dataset_name: str
    original_id: Optional[str] = None
    split: Split = Split.TRAIN
    language: str = "en"
    quality_score: Optional[float] = None
    source_url: Optional[str] = None
    additional: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["split"] = self.split.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RecordMetadata":
        d = d.copy()
        d["split"] = Split(d.get("split", "train"))
        return cls(**d)


@dataclass
class TrainingRecord:
    """
    Unified training record schema.
    
    This is the canonical format for all training data in ACI Next.
    Supports flexible input/target structures while maintaining
    consistent metadata and provenance tracking.
    """
    # Core identifiers
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source: str = ""
    source_id: Optional[str] = None
    
    # Task and modality
    task: TaskType = TaskType.INSTRUCTION_FOLLOWING
    modality: List[Modality] = field(default_factory=lambda: [Modality.TEXT])
    
    # Content fields - flexible structure
    input: Optional[str] = None
    target: Optional[str] = None
    
    # For conversation/multi-turn
    messages: List[Dict[str, str]] = field(default_factory=list)
    
    # For structured data / multimodal
    media: List[Dict[str, Any]] = field(default_factory=list)
    structured_data: Optional[Dict[str, Any]] = None
    
    # Metadata
    metadata: RecordMetadata = field(default_factory=RecordMetadata)
    
    def __post_init__(self):
        # Ensure messages have proper structure
        for msg in self.messages:
            if "role" not in msg:
                msg["role"] = "user"
            if "content" not in msg:
                msg["content"] = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "source": self.source,
            "source_id": self.source_id,
            "task": self.task.value,
            "modality": [m.value for m in self.modality],
            "input": self.input,
            "target": self.target,
            "messages": self.messages,
            "media": self.media,
            "structured_data": self.structured_data,
            "metadata": self.metadata.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingRecord":
        """Create from dictionary."""
        d = d.copy()
        d["task"] = TaskType(d.get("task", "instruction_following"))
        d["modality"] = [Modality(m) for m in d.get("modality", ["text"])]
        d["metadata"] = RecordMetadata.from_dict(d.get("metadata", {}))
        return cls(**d)
    
    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, s: str) -> "TrainingRecord":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(s))
    
    def get_text_for_training(self) -> str:
        """
        Get the primary text representation for language model training.
        Prefers conversation format, falls back to input/target.
        """
        if self.messages:
            parts = []
            for msg in self.messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"{role}: {content}")
            return "\n".join(parts)
        
        if self.input and self.target:
            return f"Input: {self.input}\nTarget: {self.target}"
        
        if self.input:
            return self.input
        
        if self.target:
            return self.target
        
        # Fallback to structured data
        if self.structured_data:
            return json.dumps(self.structured_data, ensure_ascii=False)
        
        return ""
    
    def is_valid(self, min_length: int = 10) -> bool:
        """Check if record has sufficient content for training."""
        text = self.get_text_for_training()
        return len(text.strip()) >= min_length
    
    def get_hash(self) -> str:
        """Get content hash for deduplication."""
        import hashlib
        content = self.get_text_for_training()
        return hashlib.sha256(content.encode()).hexdigest()[:16]


def create_instruction_record(
    instruction: str,
    output: str,
    input_text: str = "",
    source: str = "",
    source_id: str = "",
    task: TaskType = TaskType.INSTRUCTION_FOLLOWING,
    metadata: Optional[RecordMetadata] = None,
) -> TrainingRecord:
    """Factory for instruction-following records."""
    messages = []
    if input_text:
        messages.append({"role": "user", "content": f"{instruction}\n\n{input_text}"})
    else:
        messages.append({"role": "user", "content": instruction})
    messages.append({"role": "assistant", "content": output})
    
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source=source,
        source_id=source_id,
        task=task,
        modality=[Modality.TEXT],
        input=input_text,
        target=output,
        messages=messages,
        metadata=metadata or RecordMetadata(
            license="unknown",
            dataset_name=source,
        ),
    )


def create_conversation_record(
    messages: List[Dict[str, str]],
    source: str = "",
    source_id: str = "",
    task: TaskType = TaskType.CONVERSATION,
    metadata: Optional[RecordMetadata] = None,
) -> TrainingRecord:
    """Factory for multi-turn conversation records."""
    # Normalize messages
    normalized = []
    for msg in messages:
        normalized.append({
            "role": msg.get("role", msg.get("from", "user")),
            "content": msg.get("content", msg.get("value", msg.get("text", ""))),
        })
    
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source=source,
        source_id=source_id,
        task=task,
        modality=[Modality.TEXT],
        messages=normalized,
        metadata=metadata or RecordMetadata(
            license="unknown",
            dataset_name=source,
        ),
    )


def create_qa_record(
    question: str,
    answer: str,
    context: str = "",
    source: str = "",
    source_id: str = "",
    task: TaskType = TaskType.QUESTION_ANSWERING,
    metadata: Optional[RecordMetadata] = None,
) -> TrainingRecord:
    """Factory for QA records."""
    input_text = f"Context: {context}\nQuestion: {question}" if context else f"Question: {question}"
    
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source=source,
        source_id=source_id,
        task=task,
        modality=[Modality.TEXT],
        input=input_text,
        target=answer,
        messages=[
            {"role": "user", "content": input_text},
            {"role": "assistant", "content": answer},
        ],
        metadata=metadata or RecordMetadata(
            license="unknown",
            dataset_name=source,
        ),
    )


def create_classification_record(
    text: str,
    labels: List[str],
    source: str = "",
    source_id: str = "",
    task: TaskType = TaskType.MULTI_LABEL_CLASSIFICATION,
    metadata: Optional[RecordMetadata] = None,
) -> TrainingRecord:
    """Factory for classification records."""
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source=source,
        source_id=source_id,
        task=task,
        modality=[Modality.TEXT],
        input=text,
        target=", ".join(labels),
        messages=[
            {"role": "user", "content": f"Classify: {text}"},
            {"role": "assistant", "content": ", ".join(labels)},
        ],
        structured_data={"labels": labels},
        metadata=metadata or RecordMetadata(
            license="unknown",
            dataset_name=source,
        ),
    )


def create_reasoning_record(
    problem: str,
    solution: str,
    final_answer: str = "",
    source: str = "",
    source_id: str = "",
    task: TaskType = TaskType.REASONING,
    metadata: Optional[RecordMetadata] = None,
) -> TrainingRecord:
    """Factory for reasoning records with step-by-step solutions."""
    target = solution
    if final_answer and final_answer not in solution:
        target = f"{solution}\n\nFinal Answer: {final_answer}"
    
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source=source,
        source_id=source_id,
        task=task,
        modality=[Modality.TEXT],
        input=problem,
        target=target,
        messages=[
            {"role": "user", "content": problem},
            {"role": "assistant", "content": target},
        ],
        metadata=metadata or RecordMetadata(
            license="unknown",
            dataset_name=source,
        ),
    )