"""
Generate SHA-256 checksums for distribution artifacts.

Integrity verification is essential for public model distribution.
Always publish checksums alongside model files so downstream users
can verify downloads have not been corrupted or tampered with.
"""
from pathlib import Path
from typing import Dict, List, Optional
import hashlib


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_checksums(
    directory: str | Path,
    output_path: Optional[str | Path] = None,
    pattern: str = "*",
) -> Dict[str, str]:
    """
    Generate SHA-256 checksums for all files in a directory.

    Args:
        directory: Directory to scan recursively.
        output_path: Optional path to write a checksums file.
        pattern: Glob pattern for files to include.

    Returns:
        Dict mapping relative filename -> SHA-256 hex digest.
    """
    directory = Path(directory)
    checksums: Dict[str, str] = {}

    for file_path in sorted(directory.rglob(pattern)):
        if file_path.is_file():
            rel_path = file_path.relative_to(directory).as_posix()
            checksums[rel_path] = file_sha256(file_path)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for rel_path, digest in sorted(checksums.items()):
                f.write(f"{digest}  {rel_path}\n")

    return checksums


def write_checksums(
    files: List[str | Path],
    output_path: str | Path,
    base_dir: Optional[str | Path] = None,
) -> None:
    """
    Write SHA-256 checksums for a specific list of files.

    Args:
        files: List of file paths to checksum.
        output_path: Path to write the checksums file.
        base_dir: Base directory for relative paths (defaults to CWD).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if base_dir is None:
        base_dir = Path.cwd()
    else:
        base_dir = Path(base_dir)

    entries = []
    for f in files:
        f = Path(f)
        digest = file_sha256(f)
        try:
            rel = f.relative_to(base_dir).as_posix()
        except ValueError:
            rel = f.as_posix()
        entries.append((digest, rel))

    with open(output_path, "w") as out:
        for digest, rel in sorted(entries, key=lambda x: x[1]):
            out.write(f"{digest}  {rel}\n")
