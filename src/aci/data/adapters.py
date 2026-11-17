"""
Dataset adapters for converting various dataset formats to unified TrainingRecord schema.
"""
import json
import csv
import hashlib
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Callable
from abc import ABC, abstractmethod
from collections import defaultdict

from .schema import (
    TrainingRecord, RecordMetadata, TaskType, Modality, Split,
    create_instruction_record, create_conversation_record,
    create_qa_record, create_classification_record, create_reasoning_record
)


class DatasetAdapter(ABC):
    """Base class for dataset format adapters."""
    
    def __init__(
        self,
        source_name: str,
        license: str,
        task_type: TaskType,
        language: str = "en",
        split: Split = Split.TRAIN,
    ):
        self.source_name = source_name
        self.license = license
        self.task_type = task_type
        self.language = language
        self.split = split
        self._seen_hashes = set()
    
    @abstractmethod
    def iter_records(self, file_path: Path) -> Iterator[TrainingRecord]:
        """Iterate over records in a dataset file."""
        pass
    
    def _make_metadata(
        self,
        original_id: Optional[str] = None,
        additional: Optional[Dict[str, Any]] = None,
    ) -> RecordMetadata:
        return RecordMetadata(
            license=self.license,
            dataset_name=self.source_name,
            original_id=original_id,
            split=self.split,
            language=self.language,
            additional=additional or {},
        )
    
    def _deduplicate(self, record: TrainingRecord) -> bool:
        """Check and mark record as seen. Returns True if duplicate."""
        record_hash = record.get_hash()
        if record_hash in self._seen_hashes:
            return True
        self._seen_hashes.add(record_hash)
        return False
    
    def reset_dedup(self):
        """Reset deduplication state."""
        self._seen_hashes.clear()


class JSONLAdapter(DatasetAdapter):
    """Adapter for JSONL (JSON Lines) format."""
    
    def __init__(
        self,
        source_name: str,
        license: str,
        task_type: TaskType,
        record_transformer: Callable[[Dict[str, Any]], TrainingRecord],
        language: str = "en",
        split: Split = Split.TRAIN,
    ):
        super().__init__(source_name, license, task_type, language, split)
        self.record_transformer = record_transformer
    
    def iter_records(self, file_path: Path) -> Iterator[TrainingRecord]:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    record = self.record_transformer(data)
                    record.source = self.source_name
                    if not self._deduplicate(record):
                        yield record
                except json.JSONDecodeError as e:
                    print(f"Warning: JSON decode error in {file_path}:{line_num}: {e}")
                except Exception as e:
                    print(f"Warning: Transform error in {file_path}:{line_num}: {e}")


class JSONAdapter(DatasetAdapter):
    """Adapter for JSON array format."""
    
    def __init__(
        self,
        source_name: str,
        license: str,
        task_type: TaskType,
        record_transformer: Callable[[Dict[str, Any]], TrainingRecord],
        language: str = "en",
        split: Split = Split.TRAIN,
    ):
        super().__init__(source_name, license, task_type, language, split)
        self.record_transformer = record_transformer
    
    def iter_records(self, file_path: Path) -> Iterator[TrainingRecord]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            for item in data:
                try:
                    record = self.record_transformer(item)
                    record.source = self.source_name
                    if not self._deduplicate(record):
                        yield record
                except Exception as e:
                    print(f"Warning: Transform error: {e}")
        elif isinstance(data, dict):
            try:
                record = self.record_transformer(data)
                record.source = self.source_name
                if not self._deduplicate(record):
                    yield record
            except Exception as e:
                print(f"Warning: Transform error: {e}")


class CSVAdapter(DatasetAdapter):
    """Adapter for CSV format."""
    
    def __init__(
        self,
        source_name: str,
        license: str,
        task_type: TaskType,
        record_transformer: Callable[[Dict[str, str]], TrainingRecord],
        language: str = "en",
        split: Split = Split.TRAIN,
        encoding: str = "utf-8",
    ):
        super().__init__(source_name, license, task_type, language, split)
        self.record_transformer = record_transformer
        self.encoding = encoding
    
    def iter_records(self, file_path: Path) -> Iterator[TrainingRecord]:
        with open(file_path, 'r', encoding=self.encoding) as f:
            # Detect dialect
            sample = f.read(8192)
            f.seek(0)
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample)
            f.seek(0)
            
            reader = csv.DictReader(f, dialect=dialect)
            for row in reader:
                try:
                    record = self.record_transformer(row)
                    record.source = self.source_name
                    if not self._deduplicate(record):
                        yield record
                except Exception as e:
                    print(f"Warning: Transform error: {e}")


class ParquetAdapter(DatasetAdapter):
    """Adapter for Parquet format (requires pyarrow)."""
    
    def __init__(
        self,
        source_name: str,
        license: str,
        task_type: TaskType,
        record_transformer: Callable[[Dict[str, Any]], TrainingRecord],
        language: str = "en",
        split: Split = Split.TRAIN,
    ):
        super().__init__(source_name, license, task_type, language, split)
        self.record_transformer = record_transformer
        self._pa = None
        self._pq = None
    
    def _import_pyarrow(self):
        if self._pa is None:
            import pyarrow as pa
            import pyarrow.parquet as pq
            self._pa = pa
            self._pq = pq
    
    def iter_records(self, file_path: Path) -> Iterator[TrainingRecord]:
        self._import_pyarrow()
        
        pf = self._pq.ParquetFile(file_path)
        for batch in pf.iter_batches(batch_size=1000):
            # Convert to list of dicts
            table = self._pa.Table.from_batches([batch])
            for row in table.to_pylist():
                try:
                    record = self.record_transformer(row)
                    record.source = self.source_name
                    if not self._deduplicate(record):
                        yield record
                except Exception as e:
                    print(f"Warning: Transform error: {e}")


# ============================================================
# Pre-built transformers for known datasets
# ============================================================

def transform_goemotions(row: Dict[str, Any]) -> TrainingRecord:
    """Transform GOEMOTIONS CSV row to TrainingRecord."""
    text = row.get("text", "").strip()
    if not text:
        raise ValueError("Empty text")
    
    # Extract emotion labels
    emotion_cols = [
        "admiration", "amusement", "anger", "annoyance", "approval",
        "caring", "confusion", "curiosity", "desire", "disappointment",
        "disapproval", "disgust", "embarrassment", "excitement", "fear",
        "gratitude", "grief", "joy", "love", "nervousness", "optimism",
        "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"
    ]
    labels = [col for col in emotion_cols if row.get(col) == "1" or row.get(col) == "True"]
    
    return create_classification_record(
        text=text,
        labels=labels,
        source="goemotions",
        source_id=row.get("id", ""),
        task=TaskType.MULTI_LABEL_CLASSIFICATION,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="goemotions",
            original_id=row.get("id"),
            additional={"subreddit": row.get("subreddit"), "author": row.get("author")},
        ),
    )


def transform_gsm8k(item: Dict[str, Any]) -> TrainingRecord:
    """Transform GSM8K item to TrainingRecord."""
    question = item.get("question", "").strip()
    answer = item.get("answer", "").strip()
    
    if not question or not answer:
        raise ValueError("Missing question or answer")
    
    # Extract final answer
    final_answer = ""
    if "####" in answer:
        parts = answer.split("####")
        final_answer = parts[-1].strip()
    
    return create_reasoning_record(
        problem=question,
        solution=answer,
        final_answer=final_answer,
        source="gsm8k",
        source_id="",
        task=TaskType.MATHEMATICAL_REASONING,
        metadata=RecordMetadata(
            license="MIT",
            dataset_name="gsm8k",
        ),
    )


def transform_arc(item: Dict[str, Any]) -> TrainingRecord:
    """Transform ARC item to TrainingRecord."""
    question = item.get("question", "").strip()
    choices = item.get("choices", {})
    answer_key = item.get("answerKey", "")
    
    if not question:
        raise ValueError("Missing question")
    
    # Format choices
    if isinstance(choices, dict):
        choice_labels = choices.get("label", [])
        choice_texts = choices.get("text", [])
        choice_str = "\n".join(f"{l}. {t}" for l, t in zip(choice_labels, choice_texts))
    elif isinstance(choices, list):
        choice_str = "\n".join(f"{i}. {c}" for i, c in enumerate(choices))
    else:
        choice_str = str(choices)
    
    input_text = f"Question: {question}\nChoices:\n{choice_str}"
    target = f"Answer: {answer_key}"
    
    return create_qa_record(
        question=input_text,
        answer=target,
        source="arc_easy",
        source_id=item.get("id", ""),
        task=TaskType.REASONING,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="arc_easy",
            original_id=item.get("id"),
        ),
    )


def transform_alpaca(item: Dict[str, Any]) -> TrainingRecord:
    """Transform Alpaca item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    input_text = item.get("input", "").strip()
    output = item.get("output", "").strip()
    
    if not instruction or not output:
        raise ValueError("Missing instruction or output")
    
    return create_instruction_record(
        instruction=instruction,
        output=output,
        input_text=input_text,
        source="alpaca",
        source_id="",
        task=TaskType.INSTRUCTION_FOLLOWING,
        metadata=RecordMetadata(
            license="CC-BY-NC-4.0",
            dataset_name="alpaca",
        ),
    )


def transform_dolly(item: Dict[str, Any]) -> TrainingRecord:
    """Transform Dolly item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    context = item.get("context", "").strip()
    output = item.get("response", "").strip()
    category = item.get("category", "")
    
    if not instruction or not output:
        raise ValueError("Missing instruction or response")
    
    input_text = f"{instruction}\n\nContext: {context}" if context else instruction
    
    return create_instruction_record(
        instruction=instruction,
        output=output,
        input_text=context,
        source="dolly",
        source_id="",
        task=TaskType.INSTRUCTION_FOLLOWING,
        metadata=RecordMetadata(
            license="CC-BY-SA-3.0",
            dataset_name="dolly",
            additional={"category": category},
        ),
    )


def transform_ultrachat(item: Dict[str, Any]) -> TrainingRecord:
    """Transform UltraChat item to TrainingRecord."""
    data = item.get("data", [])
    
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("Invalid conversation format")
    
    messages = []
    for turn in data:
        if isinstance(turn, dict):
            role = turn.get("role", turn.get("from", "user"))
            content = turn.get("content", turn.get("value", turn.get("text", "")))
            messages.append({"role": role, "content": content})
        elif isinstance(turn, str):
            messages.append({"role": "user", "content": turn})
    
    if len(messages) < 2:
        raise ValueError("Conversation too short")
    
    return TrainingRecord(
        id=str(uuid.uuid4()),
        source="ultrachat",
        source_id=item.get("id", ""),
        task=TaskType.CONVERSATION,
        modality=[Modality.TEXT],
        messages=messages,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="ultrachat",
            original_id=item.get("id"),
        ),
    )


def transform_oasst1(item: Dict[str, Any]) -> TrainingRecord:
    """Transform OASST1 item to TrainingRecord."""
    # OASST1 is a conversation tree - we need to extract paths
    # This is a simplified version - full implementation would extract paths
    text = item.get("text", "").strip()
    role = item.get("role", "user")
    message_id = item.get("message_id", "")
    parent_id = item.get("parent_id", "")
    lang = item.get("lang", "en")
    
    if not text:
        raise ValueError("Empty text")
    
    if lang != "en":
        raise ValueError("Non-English")
    
    return TrainingRecord(
        id="",
        source="oasst1",
        source_id=message_id,
        task=TaskType.CONVERSATION,
        modality=[Modality.TEXT],
        messages=[{"role": role, "content": text}],
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="oasst1",
            original_id=message_id,
            language=lang,
            additional={"parent_id": parent_id},
        ),
    )


def transform_codealpaca(item: Dict[str, Any]) -> TrainingRecord:
    """Transform CodeAlpaca item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    input_text = item.get("input", "").strip()
    output = item.get("output", "").strip()
    
    if not instruction or not output:
        raise ValueError("Missing instruction or output")
    
    return create_instruction_record(
        instruction=instruction,
        output=output,
        input_text=input_text,
        source="codealpaca",
        source_id="",
        task=TaskType.CODE_GENERATION,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="codealpaca",
        ),
    )


def transform_evol_instruct(item: Dict[str, Any]) -> TrainingRecord:
    """Transform Evol-Instruct item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    output = item.get("output", "").strip()
    evol_instruction = item.get("evol_instruction", "").strip()
    
    if not instruction or not output:
        raise ValueError("Missing instruction or output")
    
    # Use evolved instruction if available
    final_instruction = evol_instruction or instruction
    
    return create_instruction_record(
        instruction=final_instruction,
        output=output,
        input_text="",
        source="evol_instruct",
        source_id="",
        task=TaskType.REASONING,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="evol_instruct",
        ),
    )


def transform_wizardlm(item: Dict[str, Any]) -> TrainingRecord:
    """Transform WizardLM item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    output = item.get("output", "").strip()
    
    if not instruction or not output:
        raise ValueError("Missing instruction or output")
    
    return create_instruction_record(
        instruction=instruction,
        output=output,
        input_text="",
        source="wizardlm",
        source_id="",
        task=TaskType.REASONING,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="wizardlm",
        ),
    )


def transform_platypus(item: Dict[str, Any]) -> TrainingRecord:
    """Transform Platypus item to TrainingRecord."""
    instruction = item.get("instruction", "").strip()
    output = item.get("output", "").strip()
    input_text = item.get("input", "").strip()
    
    if not instruction or not output:
        raise ValueError("Missing instruction or output")
    
    return create_instruction_record(
        instruction=instruction,
        output=output,
        input_text=input_text,
        source="platypus",
        source_id="",
        task=TaskType.REASONING,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="platypus",
        ),
    )


def transform_narrativeqa(item: Dict[str, Any]) -> TrainingRecord:
    """Transform NarrativeQA item to TrainingRecord."""
    question = item.get("question", "").strip()
    answer = item.get("answer", "").strip()
    document = item.get("document", "").strip()
    document_id = item.get("document_id", "")
    
    if not question or not answer:
        raise ValueError("Missing question or answer")
    
    return create_qa_record(
        question=question,
        answer=answer,
        context=document,
        source="narrativeqa",
        source_id=document_id,
        task=TaskType.LONG_CONTEXT_QA,
        metadata=RecordMetadata(
            license="Apache-2.0",
            dataset_name="narrativeqa",
            original_id=document_id,
        ),
    )


def transform_openassistant(item: Dict[str, Any]) -> TrainingRecord:
    """Transform OpenAssistant (alt) item to TrainingRecord."""
    return transform_oasst1(item)


def transform_big5_personalities(item: Dict[str, Any]) -> TrainingRecord:
    """Transform BigFive personalities item to TrainingRecord."""
    text = item.get("text", "").strip()
    traits = item.get("personality_traits", {})
    
    if not text:
        raise ValueError("Empty text")
    
    return create_classification_record(
        text=text,
        labels=[f"{k}:{v}" for k, v in traits.items()],
        source="bigfive_personalities",
        source_id="",
        task=TaskType.PERSONALITY_PREDICTION,
        metadata=RecordMetadata(
            license="MIT",
            dataset_name="bigfive_personalities",
            additional={"traits": traits},
        ),
    )


def transform_personality_reddit(row: Dict[str, Any]) -> TrainingRecord:
    """Transform Personality Reddit CSV row to TrainingRecord."""
    text = row.get("text", "").strip()
    label = row.get("label", "").strip()
    
    if not text or not label:
        raise ValueError("Missing text or label")
    
    return create_classification_record(
        text=text,
        labels=[label],
        source="personality_reddit",
        source_id="",
        task=TaskType.PERSONALITY_PREDICTION,
        metadata=RecordMetadata(
            license="CC-BY-4.0",
            dataset_name="personality_reddit",
        ),
    )


# ============================================================
# Adapter Registry
# ============================================================

class AdapterRegistry:
    """Registry of dataset adapters."""
    
    def __init__(self):
        self._adapters: Dict[str, DatasetAdapter] = {}
        self._register_defaults()
    
    def _register_defaults(self):
        """Register default adapters for known datasets."""
        
        # GOEMOTIONS (CSV)
        self.register(
            "goemotions",
            CSVAdapter(
                source_name="goemotions",
                license="Apache-2.0",
                task_type=TaskType.MULTI_LABEL_CLASSIFICATION,
                record_transformer=transform_goemotions,
            )
        )
        
        # GSM8K (JSONL)
        self.register(
            "gsm8k",
            JSONLAdapter(
                source_name="gsm8k",
                license="MIT",
                task_type=TaskType.MATHEMATICAL_REASONING,
                record_transformer=transform_gsm8k,
            )
        )
        
        # ARC Easy (JSONL)
        self.register(
            "arc_easy",
            JSONLAdapter(
                source_name="arc_easy",
                license="Apache-2.0",
                task_type=TaskType.REASONING,
                record_transformer=transform_arc,
            )
        )
        
        # Alpaca (JSONL)
        self.register(
            "alpaca",
            JSONLAdapter(
                source_name="alpaca",
                license="CC-BY-NC-4.0",
                task_type=TaskType.INSTRUCTION_FOLLOWING,
                record_transformer=transform_alpaca,
            )
        )
        
        # Dolly (JSONL)
        self.register(
            "dolly",
            JSONLAdapter(
                source_name="dolly",
                license="CC-BY-SA-3.0",
                task_type=TaskType.INSTRUCTION_FOLLOWING,
                record_transformer=transform_dolly,
            )
        )
        
        # UltraChat (JSONL)
        self.register(
            "ultrachat",
            JSONLAdapter(
                source_name="ultrachat",
                license="Apache-2.0",
                task_type=TaskType.CONVERSATION,
                record_transformer=transform_ultrachat,
            )
        )
        
        # OASST1 (JSONL)
        self.register(
            "oasst1",
            JSONLAdapter(
                source_name="oasst1",
                license="Apache-2.0",
                task_type=TaskType.CONVERSATION,
                record_transformer=transform_oasst1,
            )
        )
        
        # CodeAlpaca (JSONL)
        self.register(
            "codealpaca",
            JSONLAdapter(
                source_name="codealpaca",
                license="Apache-2.0",
                task_type=TaskType.CODE_GENERATION,
                record_transformer=transform_codealpaca,
            )
        )
        
        # Evol-Instruct (JSONL)
        self.register(
            "evol_instruct",
            JSONLAdapter(
                source_name="evol_instruct",
                license="Apache-2.0",
                task_type=TaskType.REASONING,
                record_transformer=transform_evol_instruct,
            )
        )
        
        # WizardLM (JSONL)
        self.register(
            "wizardlm",
            JSONLAdapter(
                source_name="wizardlm",
                license="Apache-2.0",
                task_type=TaskType.REASONING,
                record_transformer=transform_wizardlm,
            )
        )
        
        # Platypus (JSONL)
        self.register(
            "platypus",
            JSONLAdapter(
                source_name="platypus",
                license="Apache-2.0",
                task_type=TaskType.REASONING,
                record_transformer=transform_platypus,
            )
        )
        
        # NarrativeQA (JSONL)
        self.register(
            "narrativeqa",
            JSONLAdapter(
                source_name="narrativeqa",
                license="Apache-2.0",
                task_type=TaskType.LONG_CONTEXT_QA,
                record_transformer=transform_narrativeqa,
            )
        )
        
        # OpenAssistant alt (JSONL)
        self.register(
            "openassistant",
            JSONLAdapter(
                source_name="openassistant",
                license="Apache-2.0",
                task_type=TaskType.CONVERSATION,
                record_transformer=transform_openassistant,
            )
        )
        
        # BigFive Personalities (JSON)
        self.register(
            "bigfive_personalities",
            JSONAdapter(
                source_name="bigfive_personalities",
                license="MIT",
                task_type=TaskType.PERSONALITY_PREDICTION,
                record_transformer=transform_big5_personalities,
            )
        )
        
        # Personality Reddit (CSV)
        self.register(
            "personality_reddit",
            CSVAdapter(
                source_name="personality_reddit",
                license="CC-BY-4.0",
                task_type=TaskType.PERSONALITY_PREDICTION,
                record_transformer=transform_personality_reddit,
            )
        )
    
    def register(self, name: str, adapter: DatasetAdapter):
        """Register an adapter."""
        self._adapters[name] = adapter
    
    def get(self, name: str) -> Optional[DatasetAdapter]:
        """Get adapter by name."""
        return self._adapters.get(name)
    
    def list_adapters(self) -> List[str]:
        """List all registered adapter names."""
        return list(self._adapters.keys())
    
    def create_adapter(
        self,
        name: str,
        source_name: str,
        license: str,
        task_type: TaskType,
        format: str,
        record_transformer: Callable,
        **kwargs
    ) -> DatasetAdapter:
        """Create and register a new adapter."""
        adapter_map = {
            "jsonl": JSONLAdapter,
            "json": JSONAdapter,
            "csv": CSVAdapter,
            "parquet": ParquetAdapter,
        }
        
        if format not in adapter_map:
            raise ValueError(f"Unsupported format: {format}")
        
        adapter_class = adapter_map[format]
        adapter = adapter_class(
            source_name=source_name,
            license=license,
            task_type=task_type,
            record_transformer=record_transformer,
            **kwargs
        )
        self.register(name, adapter)
        return adapter


# Global registry instance
_default_registry = AdapterRegistry()


def get_adapter(name: str) -> Optional[DatasetAdapter]:
    """Get adapter from default registry."""
    return _default_registry.get(name)


def get_registry() -> AdapterRegistry:
    """Get default registry."""
    return _default_registry