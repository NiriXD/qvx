"""Fast, offline unit & API tests for QVX Phase 1."""

from __future__ import annotations

import json
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from engine import db as db_mod
from engine import embeddings, guardrails, indexer as indexer_mod
from engine.db import Database
from engine.indexer import Indexer
from engine.server import create_app


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolate all QVX state in tmp_path and stub embeddings for determinism."""
    monkeypatch.setattr(db_mod, "THUMBS_DIR", tmp_path / "thumbnails")
    (tmp_path / "thumbnails").mkdir()
    monkeypatch.setattr(indexer_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(indexer_mod, "SCREENS_DIR", tmp_path / "screens")
    (tmp_path / "screens").mkdir()

    # Deterministic 4-D embedding stub: first dim = "secrets", second = "invoices".
    def fake_embed_one(text: str, model_name=None):
        t = text.lower()
        v = np.array(
            [
                1.0 if any(k in t for k in ("password", "secret", "api_key", "key=")) else 0.05,
                1.0 if any(k in t for k in ("invoice", "billing", "receipt")) else 0.05,
                1.0 if "sourdough" in t or "recipe" in t else 0.05,
                0.2,
            ],
            dtype=np.float32,
        )
        return v / np.linalg.norm(v)

    monkeypatch.setattr(embeddings, "embed_one", fake_embed_one)
    monkeypatch.setattr(embeddings, "cached_query_embedding", lambda q, m=None: fake_embed_one(q).tobytes())
    monkeypatch.setattr(embeddings, "status", lambda: {"available": True, "model": "stub-onnx", "error": None})

    database = Database(tmp_path / "qvx.db")
    return tmp_path, database, Indexer(database)


def test_guardrails_auto_exclusions_and_allow(env):
    _, database, _ = env
    for path in (
        "/home/u/.ssh/id_rsa",
        "/home/u/project/.env.local",
        "/home/u/.config/google-chrome/Default/Login Data",
        "/home/u/.mozilla/firefox/abc.default/logins.json",
        "/home/u/Documents/KeePass.kdbx",
    ):
        blocked, reason = guardrails.is_excluded(path, database)
        assert blocked, path
        assert reason

    assert not guardrails.is_excluded("/home/u/Documents/notes.md", database)[0]

    # Explicit user allow overrides automatic exclusion
    guardrails.allow_path(database, "/home/u/project/.env.local")
    assert not guardrails.is_excluded("/home/u/project/.env.local", database)[0]

    # Explicit user exclusion takes precedence over allow
    database.add_exclusion("/home/u/project/.env.local", "Changed my mind")
    assert guardrails.is_excluded("/home/u/project/.env.local", database)[0]


def test_sensitive_detection_and_redaction():
    text = (
        "Notes\nOPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "password: hunter2secret\n-----BEGIN RSA PRIVATE KEY-----"
    )
    reasons = guardrails.detect_sensitive_content(text, "notes.txt")
    assert "API key" in reasons
    assert "Password / credential" in reasons
    assert "Private key" in reasons
    redacted = guardrails.redact_sensitive(text)
    assert "sk-proj-" not in redacted
    assert "hunter2secret" not in redacted
    assert "password:" in redacted


def test_filename_only_secret_detection(env):
    tmp, database, indexer = env
    for name in (
        "passwords.txt", "Passwords.txt", "mypassword.md", "auth_notes.md",
        "2FA_backup.txt", "totp.txt", "secrets.md", "api_keys.json",
        "recovery_codes.pdf", "token.txt", "db-key.txt",
    ):
        assert guardrails.filename_sensitive_reason(name) == guardrails.SENSITIVE_FILENAME_BADGE, name
        assert guardrails.SENSITIVE_FILENAME_BADGE in guardrails.detect_sensitive_content("", name)
    for name in ("author.txt", "keyboard_shortcuts.md", "invoice_march.pdf", "notes.md"):
        assert guardrails.filename_sensitive_reason(name) is None, name

    p = tmp / "Passwords.txt"
    p.write_text("bank password: super-secret-value-123", encoding="utf-8")
    assert indexer.index_path(p)
    item = database.get_item(p)
    assert bool(item["is_sensitive"]) is True
    assert guardrails.SENSITIVE_FILENAME_BADGE in json.loads(item["sensitive_reasons"])
    assert item["extracted_text"] == ""
    assert item["thumbnail_path"] is None
    results = database.search("passwords")
    assert results and results[0]["is_sensitive"]
    assert "super-secret-value-123" not in results[0]["snippet"]


def test_hybrid_search_ranking_and_redaction(env):
    _, database, _ = env
    database.set_setting("embedding_model", "stub-onnx")
    database.upsert_item(
        id="secrets", source_type="file", file_path="/tmp/notes.txt", title="notes.txt",
        extracted_text="My password: hunter2secret and OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        timestamp=time.time(), mtime=1, size_bytes=90,
        embedding_blob=embeddings.embed_one("password secret").tobytes(),
        embedding_model="stub-onnx",
        is_sensitive=True,
        sensitive_reasons=guardrails.detect_sensitive_content("password: hunter2secret"),
    )
    database.upsert_item(
        id="invoice", source_type="file", file_path="/tmp/invoice_march.pdf", title="invoice_march.pdf",
        extracted_text="PDF invoice from last month, billing total $420",
        timestamp=time.time(), mtime=1, size_bytes=400,
        embedding_blob=embeddings.embed_one("invoice billing").tobytes(),
        embedding_model="stub-onnx",
    )
    database.upsert_item(
        id="recipe", source_type="file", file_path="/tmp/sourdough.md", title="sourdough.md",
        extracted_text="Sourdough bread recipe with flour water and salt",
        timestamp=time.time(), mtime=1, size_bytes=60,
        embedding_blob=embeddings.embed_one("sourdough recipe").tobytes(),
        embedding_model="stub-onnx",
    )

    r1 = database.search("that file that has passwords in it")
    assert r1[0]["title"] == "notes.txt"
    assert r1[0]["is_sensitive"]
    assert "hunter2secret" not in r1[0]["snippet"]
    assert "••••••" in r1[0]["snippet"]

    r2 = database.search("PDF invoice from last month")
    assert r2[0]["title"] == "invoice_march.pdf"

    r3 = database.search("invoice", source_filter="screen")
    assert r3 == []


def test_indexer_text_pdf_thumbnail_and_screen(env):
    tmp, database, indexer = env

    md = tmp / "notes.md"
    md.write_text("Quarterly project notes and action items", encoding="utf-8")
    assert indexer.index_path(md)
    item = database.get_item(md)
    assert "Quarterly project notes" in item["extracted_text"]
    assert item["embedding_blob"] is not None

    # Re-indexing an unchanged file is a no-op
    assert not indexer.index_path(md)

    # Minimal PDF with extractable text
    pdf = tmp / "invoice.pdf"
    pdf.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 49 >> stream\nBT /F1 12 Tf 72 720 Td (Invoice 42 Total) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    )
    assert indexer.index_path(pdf)
    pdf_item = database.get_item(pdf)
    assert "Invoice 42 Total" in pdf_item["extracted_text"]

    # Image -> WebP thumbnail + screen ingestion
    img = tmp / "shot.png"
    Image.new("RGB", (80, 40), (139, 92, 246)).save(img)
    assert indexer.index_path(img)
    assert any((tmp / "thumbnails").iterdir())
    screen = indexer.index_screen(img.read_bytes(), name="capture.png")
    assert screen["file_path"].endswith("capture.png")
    assert database.get_item(screen["file_path"], "screen") is not None


def test_forget_exclude_pause_and_storage_cap(env):
    _, database, _ = env
    p = "/tmp/secret_notes.txt"
    database.upsert_item(
        id="x", source_type="file", file_path=p, title="secret_notes.txt",
        extracted_text="password: hunter2", timestamp=time.time(), size_bytes=16,
    )
    guardrails.forget_and_exclude(database, p)
    assert database.get_item(p) is None
    assert guardrails.is_excluded(p, database)[0]

    guardrails.set_paused(database, True)
    assert guardrails.is_paused(database)
    guardrails.set_paused(database, False)
    assert not guardrails.is_paused(database)

    database.set_setting("storage_cap_mb", 1)
    # Insert a large text entry to push footprint past cap
    database.upsert_item(
        id="big", source_type="file", file_path="/tmp/big.txt", title="big.txt",
        extracted_text="A" * 1_200_000, timestamp=time.time(), size_bytes=1_200_000,
    )
    assert guardrails.enforce_storage_cap(database, cap_mb=1) >= 1
    assert database.stats()["total_bytes"] < 2 * 1024 * 1024


def test_api_endpoints(env):
    tmp, database, indexer = env
    app = create_app(db=database, indexer=indexer)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        status = client.get("/api/status").json()
        assert status["count"] == 0
        assert client.get("/api/search?q=anything").json()["count"] == 0

        folder = tmp / "docs"
        folder.mkdir()
        (folder / "hello.md").write_text("Hello QVX world", encoding="utf-8")
        r = client.post("/api/folders", json={"path": str(folder)})
        assert r.status_code == 200
        assert client.get("/api/search?q=hello").json()["count"] == 1

        r = client.post("/api/settings", json={"paused": True, "storage_cap_mb": 128})
        assert r.status_code == 200
        assert client.get("/api/status").json()["paused"] is True

        r = client.post("/api/exclusions", json={"path": str(folder / "hello.md")})
        assert r.status_code == 200
        assert client.get("/api/search?q=hello").json()["count"] == 0

        r = client.post("/api/allow", json={"path": str(folder / "hello.md")})
        assert r.status_code == 200
        assert len(client.get("/api/settings").json()["settings"]["allowed_paths"]) == 1

        assert client.delete(f"/api/folders?path={folder}").status_code == 200
        assert client.get("/thumbnails/nonexistent.webp").status_code == 404
