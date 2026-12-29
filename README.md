# QVX

**100% local, privacy-first semantic file and screen memory engine for Windows and Linux.**

Search your computer the way humans actually remember things—using natural language instead of exact filenames or folder paths—without sending a single byte to the cloud.

## Features

- **Hybrid Semantic Search:** Combines SQLite FTS5 keyword matching with lightweight CPU-friendly ONNX embeddings (`BAAI/bge-small-en-v1.5`, ~67 MB, zero PyTorch bloat).
- **Built-in Privacy Guardrails:** Automatically excludes `.ssh`, `.gnupg`, `.env`, browser credential databases, and password manager vaults. Filenames matching `password`, `auth`, `2fa`, `secret`, `token`, or `recovery` are flagged with a lock icon without reading or storing their contents.
- **Fast CLI & Native Monochrome UI:** Instant terminal queries (`qvx "the one that had a login"`) alongside a clean local web/app interface (`qvx ui`).
- **Smart Context Icons:** Automatically classifies bills, invoices, notes, code, games, images, and sensitive files.

## Quick Start

```bash
pip install qvx

# Index a folder
qvx index ~/Documents

# Search by natural memory
qvx "that file that has passwords in it"
qvx "electricity bill from last month"

# Launch the local UI
qvx ui
```

## Run from Source

```bash
git clone https://github.com/NiriXD/qvx.git
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## License

MIT License — Free and Open-Source Software (FOSS).
