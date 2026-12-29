"""Paths and default configuration for QVX.

QVX stores everything locally: the SQLite index, generated thumbnails, and
cached ONNX embedding models. No telemetry, no network calls (except the
one-time model download on first use, which can be pre-seeded offline).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "qvx"

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif",
}

TEXT_EXTS = {
    ".md", ".markdown", ".mdx", ".txt", ".text", ".rst", ".log", ".csv",
    ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".conf", ".xml", ".html", ".htm", ".css", ".scss", ".js", ".jsx",
    ".mjs", ".ts", ".tsx", ".py", ".pyi", ".java", ".kt", ".c", ".h",
    ".cpp", ".hpp", ".cc", ".cs", ".go", ".rs", ".rb", ".php", ".sh",
    ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".sql", ".dart", ".swift",
    ".lua", ".r", ".m", ".tex", ".bib", ".dockerfile", ".makefile",
}

# Embedding model: small, CPU-friendly ONNX model (384 dims, ~90 MB).
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULTS = {
    "embedding_model": DEFAULT_EMBEDDING_MODEL,
    "storage_cap_mb": 512,          # Max size of extracted text + thumbnails + DB
    "max_file_mb": 25,              # Skip files larger than this
    "max_text_chars": 200_000,      # Max characters extracted per file
    "max_embed_chars": 6_000,       # Max characters sent to the embedding model
    "max_thumbnail_px": 320,        # Longest edge of WebP thumbnails
    "paused": False,
    "auto_index": True,
    "allowed_paths": [],            # Explicit user overrides for sensitive paths
    "screen_folder": None,          # Optional folder for persistent screen captures
}


def data_dir() -> Path:
    """Return the platform-appropriate local application data directory."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        path = Path(base) / APP_NAME
    elif sys.platform == "darwin":
        path = Path(os.path.expanduser("~")) / "Library" / "Application Support" / APP_NAME
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
        path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


DATA_DIR = data_dir()
DB_PATH = DATA_DIR / "qvx.db"
THUMBS_DIR = DATA_DIR / "thumbnails"
MODELS_DIR = DATA_DIR / "models"

THUMBS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def settings_path() -> Path:
    return DATA_DIR / "settings.json"
