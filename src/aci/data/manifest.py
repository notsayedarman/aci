"""
Manifest manager for dataset tracking and versioning.
"""
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime


@dataclass
class DatasetEntry:
    """Single dataset entry in manifest."""
    name: str
    source: str
    original_repo: str
    location: str
    format: str
    files: List[str]
    estimated_records: int
    columns: List[str]
    task: str
    modalities: List[str]
    license: str
    license_url: str
    commercial_use: bool
    quality_issues: List[str]
    recommended_preprocessing: List[str]
    capability_mapping: List[str]
    checksum: Optional[str] = None
    downloaded_at: Optional[str] = None
    version: str = "1.0"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DatasetEntry":
        return cls(**d)


@dataclass
class Manifest:
    """Complete dataset manifest."""
    version: str = "1.0"
    created: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    source_repo: str = ""
    total_datasets: int = 0
    total_records: int = 0
    datasets: List[DatasetEntry] = field(default_factory=list)
    unified_dataset: Optional[Dict[str, Any]] = None
    missing_capabilities: Dict[str, List[str]] = field(default_factory=dict)
    license_summary: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["datasets"] = [ds.to_dict() for ds in self.datasets]
        return d
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Manifest":
        d = d.copy()
        d["datasets"] = [DatasetEntry.from_dict(ds) for ds in d.get("datasets", [])]
        return cls(**d)
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_json(cls, s: str) -> "Manifest":
        return cls.from_dict(json.loads(s))


class ManifestManager:
    """Manages dataset manifests and versioning."""
    
    def __init__(self, manifest_path: Path):
        self.manifest_path = Path(manifest_path)
        self.manifest: Optional[Manifest] = None
    
    def load(self) -> Manifest:
        """Load manifest from disk."""
        if self.manifest_path.exists():
            with open(self.manifest_path, 'r') as f:
                self.manifest = Manifest.from_json(f.read())
        else:
            self.manifest = Manifest()
        return self.manifest
    
    def save(self):
        """Save manifest to disk."""
        if self.manifest:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.manifest_path, 'w') as f:
                f.write(self.manifest.to_json())
    
    def create_from_directory(self, data_dir: Path) -> Manifest:
        """Create manifest by scanning data directory."""
        self.manifest = Manifest(
            source_repo="aci",
            created=datetime.utcnow().isoformat(),
        )
        
        # Scan for dataset directories
        for dataset_dir in data_dir.iterdir():
            if not dataset_dir.is_dir() or dataset_dir.name.startswith('.'):
                continue
            
            # Try to infer dataset info
            entry = self._infer_dataset_entry(dataset_dir)
            if entry:
                self.manifest.datasets.append(entry)
        
        self.manifest.total_datasets = len(self.manifest.datasets)
        self.manifest.total_records = sum(d.estimated_records for d in self.manifest.datasets)
        
        self.save()
        return self.manifest
    
    def _infer_dataset_entry(self, dataset_dir: Path) -> Optional[DatasetEntry]:
        """Infer dataset metadata from directory structure."""
        # This is a simplified inference - in practice you'd have more metadata
        files = list(dataset_dir.rglob("*"))
        data_files = [f for f in files if f.suffix in ['.csv', '.json', '.jsonl', '.parquet']]
        
        if not data_files:
            return None
        
        # Determine format
        suffixes = [f.suffix for f in data_files]
        format_map = {'.csv': 'csv', '.json': 'json', '.jsonl': 'jsonl', '.parquet': 'parquet'}
        format = format_map.get(suffixes[0], 'unknown')
        
        # Estimate records
        estimated = 0
        for f in data_files[:3]:  # Sample first 3 files
            try:
                if f.suffix == '.jsonl':
                    with open(f, 'r') as fp:
                        estimated += sum(1 for _ in fp)
                elif f.suffix == '.csv':
                    with open(f, 'r') as fp:
                        estimated += sum(1 for _ in fp) - 1  # minus header
            except:
                pass
        
        return DatasetEntry(
            name=dataset_dir.name,
            source="local",
            original_repo="",
            location=str(dataset_dir),
            format=format,
            files=[str(f.relative_to(dataset_dir.parent)) for f in data_files],
            estimated_records=estimated,
            columns=[],
            task="unknown",
            modalities=["text"],
            license="unknown",
            license_url="",
            commercial_use=False,
            quality_issues=[],
            recommended_preprocessing=[],
            capability_mapping=[],
        )
    
    def add_dataset(self, entry: DatasetEntry):
        """Add or update a dataset entry."""
        if not self.manifest:
            self.load()
        
        # Remove existing with same name
        self.manifest.datasets = [d for d in self.manifest.datasets if d.name != entry.name]
        self.manifest.datasets.append(entry)
        self.manifest.total_datasets = len(self.manifest.datasets)
        self.manifest.total_records = sum(d.estimated_records for d in self.manifest.datasets)
        self.save()
    
    def get_dataset(self, name: str) -> Optional[DatasetEntry]:
        """Get dataset by name."""
        if not self.manifest:
            self.load()
        for d in self.manifest.datasets:
            if d.name == name:
                return d
        return None
    
    def list_datasets(self) -> List[str]:
        """List all dataset names."""
        if not self.manifest:
            self.load()
        return [d.name for d in self.manifest.datasets]
    
    def compute_checksum(self, file_path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def verify_integrity(self) -> Dict[str, bool]:
        """Verify checksums of all dataset files."""
        if not self.manifest:
            self.load()
        
        results = {}
        for entry in self.manifest.datasets:
            if not entry.checksum:
                results[entry.name] = None
                continue
            
            all_valid = True
            for file_rel in entry.files:
                file_path = self.manifest_path.parent / file_rel
                if file_path.exists():
                    current = self.compute_checksum(file_path)
                    if current != entry.checksum:
                        all_valid = False
                        break
                else:
                    all_valid = False
                    break
            results[entry.name] = all_valid
        
        return results


def create_manifest_from_legacy(
    legacy_manifest_path: Path,
    output_path: Path,
) -> Manifest:
    """Convert legacy manifest format to new format."""
    with open(legacy_manifest_path, 'r') as f:
        legacy = json.load(f)
    
    manifest = Manifest(
        version="2.0",
        created=datetime.utcnow().isoformat(),
        source_repo="Artificial_Cognitive_Intelligence",
    )
    
    for name, info in legacy.items():
        if not isinstance(info, dict):
            continue
        
        entry = DatasetEntry(
            name=name,
            source=info.get("source", "unknown"),
            original_repo=info.get("original_repo", ""),
            location=info.get("result", info.get("location", "")),
            format=info.get("format", "unknown"),
            files=[info.get("location", "")],
            estimated_records=info.get("estimated_records", 0),
            columns=info.get("columns", []),
            task=info.get("task", "unknown"),
            modalities=info.get("modalities", ["text"]),
            license=info.get("license", "unknown"),
            license_url=info.get("license_url", ""),
            commercial_use=info.get("commercial_use", False),
            quality_issues=info.get("quality_issues", []),
            recommended_preprocessing=info.get("recommended_preprocessing", []),
            capability_mapping=info.get("capability_mapping", []),
        )
        manifest.datasets.append(entry)
    
    manifest.total_datasets = len(manifest.datasets)
    manifest.total_records = sum(d.estimated_records for d in manifest.datasets)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(manifest.to_json())
    
    return manifest