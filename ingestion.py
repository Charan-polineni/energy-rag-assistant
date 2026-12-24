"""Bounded, deterministic ingestion of local UTF-8 text documents."""
import os
from pathlib import Path

MAX_FILES = 1000
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 10_000_000


def load_text_documents(directory, *, max_files=MAX_FILES,
                        max_file_bytes=MAX_FILE_BYTES,
                        max_total_bytes=MAX_TOTAL_BYTES):
    """Load .txt files under a corpus root using safe relative source IDs.

    Symlinks are skipped, traversal does not follow symlinked directories,
    file count and byte limits are enforced before reading, and UTF-8 must be
    valid. This is a local demo ingestion boundary, not malware scanning.
    """
    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("document corpus path must be a directory")
    if min(max_files, max_file_bytes, max_total_bytes) < 1:
        raise ValueError("ingestion limits must be positive")

    documents = {}
    total_bytes = 0
    seen_files = 0
    for current, dirs, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(name for name in dirs
                         if not (current_path / name).is_symlink())
        for filename in sorted(filenames):
            path = current_path / filename
            if path.is_symlink() or path.suffix.lower() != ".txt":
                continue
            relative = path.relative_to(root).as_posix()
            seen_files += 1
            if seen_files > max_files:
                raise ValueError("document corpus exceeds file-count limit")
            size = path.stat().st_size
            if size > max_file_bytes:
                raise ValueError("document exceeds per-file byte limit: " + relative)
            total_bytes += size
            if total_bytes > max_total_bytes:
                raise ValueError("document corpus exceeds total byte limit")
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("document is not valid UTF-8: " + relative) from exc
            content = content.strip()
            if content:
                documents[relative] = content

    if not documents:
        raise ValueError("no non-empty .txt documents found in corpus")
    return documents
