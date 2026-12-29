"""SQLite persistence and hybrid (FTS5 + cosine vector) semantic search.

All data stays on disk in a single local SQLite database. Search blends:
  * FTS5 BM25 keyword matching (exact identifiers, filenames, quoted terms)
  * cosine similarity over normalized FastEmbed ONNX embeddings (natural language)
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import embeddings
from .config import DB_PATH, DEFAULTS, IMAGE_EXTS, THUMBS_DIR

log = logging.getLogger("qvx.db")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
    "has", "have", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "that", "the", "this", "to", "was", "were", "what", "which", "with",
    "where", "who", "about", "some", "there", "please", "find", "show",
    "get", "give", "file", "files", "document", "something",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_\u00c0-\uffff]{2,}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id              TEXT PRIMARY KEY,
    source_type     TEXT NOT NULL DEFAULT 'file',
    file_path       TEXT NOT NULL,
    title           TEXT NOT NULL,
    extracted_text  TEXT NOT NULL DEFAULT '',
    timestamp       REAL NOT NULL,
    mtime           REAL NOT NULL DEFAULT 0,
    size_bytes      INTEGER NOT NULL DEFAULT 0,
    thumbnail_path  TEXT,
    embedding_blob  BLOB,
    embedding_model TEXT,
    is_sensitive    INTEGER NOT NULL DEFAULT 0,
    sensitive_reasons TEXT NOT NULL DEFAULT '[]',
    UNIQUE(file_path, source_type)
);
CREATE INDEX IF NOT EXISTS idx_items_path ON items(file_path);
CREATE INDEX IF NOT EXISTS idx_items_type ON items(source_type);
CREATE INDEX IF NOT EXISTS idx_items_timestamp ON items(timestamp DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    title, extracted_text, file_path,
    content='items', content_rowid='rowid',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
    INSERT INTO items_fts(rowid, title, extracted_text, file_path)
    VALUES (new.rowid, new.title, new.extracted_text, new.file_path);
END;
CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, title, extracted_text, file_path)
    VALUES ('delete', old.rowid, old.title, old.extracted_text, old.file_path);
END;
CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, title, extracted_text, file_path)
    VALUES ('delete', old.rowid, old.title, old.extracted_text, old.file_path);
    INSERT INTO items_fts(rowid, title, extracted_text, file_path)
    VALUES (new.rowid, new.title, new.extracted_text, new.file_path);
END;

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watched_folders (
    path      TEXT PRIMARY KEY,
    enabled   INTEGER NOT NULL DEFAULT 1,
    recursive INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS exclusions (
    path       TEXT PRIMARY KEY,
    reason     TEXT NOT NULL DEFAULT 'User excluded',
    auto       INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
"""


def tokenize(query: str, keep_stopwords: bool = False) -> list[str]:
    tokens = [t.lower() for t in TOKEN_RE.findall(query.lower())]
    if keep_stopwords:
        return tokens
    meaningful = [t for t in tokens if t not in STOPWORDS]
    return meaningful or tokens


def fts_match_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression from free-form natural language."""
    tokens = tokenize(query)
    if not tokens:
        return ""
    # Prefix matching makes partial words and plurals work.
    return " OR ".join(f'"{t}"*' for t in tokens[:16])


class Database:
    """Thread-safe SQLite store with hybrid semantic search."""

    def __init__(self, path: Path | str = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return DEFAULTS.get(key, default)
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def set_setting(self, key: str, value: Any) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )
            conn.commit()

    def all_settings(self) -> dict[str, Any]:
        result = dict(DEFAULTS)
        with self._connect() as conn:
            for row in conn.execute("SELECT key, value FROM settings"):
                try:
                    result[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    result[row["key"]] = row["value"]
        return result

    # ------------------------------------------------------------------
    # Watched folders & exclusions
    # ------------------------------------------------------------------

    def watched_folders(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, enabled, recursive, created_at FROM watched_folders ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def add_watched_folder(self, path: str | Path, recursive: bool = True) -> None:
        p = str(Path(path).expanduser().resolve())
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO watched_folders(path, enabled, recursive, created_at) "
                "VALUES (?, 1, ?, ?) ON CONFLICT(path) DO UPDATE SET enabled=1, recursive=excluded.recursive",
                (p, int(recursive), time.time()),
            )
            conn.commit()

    def remove_watched_folder(self, path: str | Path) -> None:
        p = str(Path(path).expanduser().resolve())
        with self._write_lock, self._connect() as conn:
            conn.execute("DELETE FROM watched_folders WHERE path = ?", (p,))
            conn.commit()

    def exclusions(self, auto: bool | None = None) -> list[dict[str, Any]]:
        sql = "SELECT path, reason, auto, created_at FROM exclusions"
        params: tuple = ()
        if auto is not None:
            sql += " WHERE auto = ?"
            params = (int(auto),)
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def add_exclusion(self, path: str | Path, reason: str = "User excluded", auto: bool = False) -> None:
        p = str(Path(path).expanduser().resolve())
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO exclusions(path, reason, auto, created_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET reason=excluded.reason, auto=excluded.auto",
                (p, reason, int(auto), time.time()),
            )
            conn.commit()

    def remove_exclusion(self, path: str | Path) -> None:
        p = str(Path(path).expanduser().resolve())
        with self._write_lock, self._connect() as conn:
            conn.execute("DELETE FROM exclusions WHERE path = ?", (p,))
            conn.commit()

    def is_user_excluded(self, path: str | Path) -> bool:
        p = str(Path(path).expanduser().resolve())
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM exclusions WHERE path = ?", (p,)).fetchone() is not None

    # ------------------------------------------------------------------
    # Items
    # ------------------------------------------------------------------

    def upsert_item(
        self,
        *,
        id: str,
        source_type: str,
        file_path: str | Path,
        title: str,
        extracted_text: str,
        timestamp: float | None = None,
        mtime: float = 0.0,
        size_bytes: int = 0,
        thumbnail_path: str | None = None,
        embedding_blob: bytes | None = None,
        embedding_model: str | None = None,
        is_sensitive: bool = False,
        sensitive_reasons: Iterable[str] = (),
    ) -> None:
        reason_json = json.dumps(list(sensitive_reasons))
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO items (
                    id, source_type, file_path, title, extracted_text, timestamp,
                    mtime, size_bytes, thumbnail_path, embedding_blob, embedding_model,
                    is_sensitive, sensitive_reasons
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path, source_type) DO UPDATE SET
                    title=excluded.title,
                    extracted_text=excluded.extracted_text,
                    timestamp=excluded.timestamp,
                    mtime=excluded.mtime,
                    size_bytes=excluded.size_bytes,
                    thumbnail_path=excluded.thumbnail_path,
                    embedding_blob=excluded.embedding_blob,
                    embedding_model=excluded.embedding_model,
                    is_sensitive=excluded.is_sensitive,
                    sensitive_reasons=excluded.sensitive_reasons
                """,
                (
                    id, source_type, str(file_path), title, extracted_text,
                    timestamp if timestamp is not None else time.time(),
                    mtime, size_bytes, thumbnail_path, embedding_blob,
                    embedding_model, int(is_sensitive), reason_json,
                ),
            )
            conn.commit()

    def get_item(self, file_path: str | Path, source_type: str = "file") -> dict[str, Any] | None:
        p = str(Path(file_path).expanduser().resolve())
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM items WHERE file_path = ? AND source_type = ?", (p, source_type)
            ).fetchone()
        return dict(row) if row else None

    def item_mtime(self, file_path: str | Path, source_type: str = "file") -> float | None:
        p = str(Path(file_path).expanduser().resolve())
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mtime FROM items WHERE file_path = ? AND source_type = ?", (p, source_type)
            ).fetchone()
        return float(row["mtime"]) if row else None

    def delete_item(self, file_path: str | Path, source_type: str | None = None) -> list[str]:
        """Delete matching items and return thumbnail paths that can be cleaned up."""
        p = str(Path(file_path).expanduser().resolve())
        with self._write_lock, self._connect() as conn:
            if source_type:
                rows = conn.execute(
                    "SELECT thumbnail_path FROM items WHERE file_path = ? AND source_type = ?",
                    (p, source_type),
                ).fetchall()
                conn.execute("DELETE FROM items WHERE file_path = ? AND source_type = ?", (p, source_type))
            else:
                rows = conn.execute("SELECT thumbnail_path FROM items WHERE file_path = ?", (p,)).fetchall()
                conn.execute("DELETE FROM items WHERE file_path = ?", (p,))
            conn.commit()
        return [r["thumbnail_path"] for r in rows if r["thumbnail_path"]]

    def delete_older_than(self, cutoff: float) -> list[str]:
        with self._write_lock, self._connect() as conn:
            rows = conn.execute("SELECT thumbnail_path FROM items WHERE timestamp < ?", (cutoff,)).fetchall()
            conn.execute("DELETE FROM items WHERE timestamp < ?", (cutoff,))
            conn.commit()
        return [r["thumbnail_path"] for r in rows if r["thumbnail_path"]]

    def all_items(self, include_embeddings: bool = False) -> list[dict[str, Any]]:
        cols = "*" if include_embeddings else (
            "id, source_type, file_path, title, extracted_text, timestamp, mtime, "
            "size_bytes, thumbnail_path, embedding_model, is_sensitive, sensitive_reasons"
        )
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {cols} FROM items ORDER BY timestamp DESC").fetchall()
        return [dict(r) for r in rows]

    def items_without_embedding(self, model_name: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM items WHERE embedding_blob IS NULL OR embedding_model != ?",
                (model_name,),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS size_bytes, "
                "COALESCE(SUM(LENGTH(extracted_text)), 0) AS text_bytes, "
                "SUM(CASE WHEN source_type='screen' THEN 1 ELSE 0 END) AS screens, "
                "SUM(CASE WHEN is_sensitive=1 THEN 1 ELSE 0 END) AS sensitive "
                "FROM items"
            ).fetchone()
            db_bytes = self.path.stat().st_size if self.path.exists() else 0
            for suffix in ("-wal", "-shm"):
                side = Path(str(self.path) + suffix)
                if side.exists():
                    db_bytes += side.stat().st_size
        thumb_bytes = sum(p.stat().st_size for p in THUMBS_DIR.iterdir() if p.is_file()) if THUMBS_DIR.exists() else 0
        return {
            "count": int(row["count"] or 0),
            "size_bytes": int(row["size_bytes"] or 0),
            "text_bytes": int(row["text_bytes"] or 0),
            "screens": int(row["screens"] or 0),
            "sensitive": int(row["sensitive"] or 0),
            "db_bytes": db_bytes,
            "thumb_bytes": thumb_bytes,
            "total_bytes": db_bytes + thumb_bytes,
        }

    def oldest_items(self, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, file_path, source_type, thumbnail_path, timestamp FROM items "
                "ORDER BY timestamp ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        source_filter: str = "all",
        limit: int = 24,
        redact: bool = True,
    ) -> list[dict[str, Any]]:
        """Return ranked results combining FTS5 BM25 and cosine similarity."""
        query = query.strip()
        if not query:
            return self.recent(limit=limit, source_filter=source_filter, redact=redact)

        tokens = tokenize(query)
        fts_expr = fts_match_query(query)
        candidate_limit = max(limit * 8, 120)

        # 1) Keyword scores via FTS5 BM25
        keyword_scores: dict[int, float] = {}
        if fts_expr:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT rowid, bm25(items_fts, 6.0, 1.0, 2.0) AS rank "
                        "FROM items_fts WHERE items_fts MATCH ? ORDER BY rank LIMIT ?",
                        (fts_expr, candidate_limit),
                    ).fetchall()
                for r in rows:
                    # bm25 is negative for better matches.
                    keyword_scores[int(r["rowid"])] = max(0.05, min(1.0, 0.5 + (-float(r["rank"])) / 18.0))
            except sqlite3.OperationalError as exc:
                log.warning("FTS5 query failed (%s): %s", fts_expr, exc)

        # 2) Vector scores via cosine similarity over normalized float32 blobs
        vector_scores: dict[int, float] = {}
        qvec_bytes = embeddings.cached_query_embedding(query)
        model_name = self.get_setting("embedding_model")
        if qvec_bytes is not None:
            try:
                import numpy as np

                qvec = np.frombuffer(qvec_bytes, dtype=np.float32)
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT rowid, embedding_blob FROM items "
                        "WHERE embedding_blob IS NOT NULL AND embedding_model = ?",
                        (model_name,),
                    ).fetchall()
                dim = qvec.size
                valid = [
                    (int(r["rowid"]), np.frombuffer(r["embedding_blob"], dtype=np.float32))
                    for r in rows
                    if len(r["embedding_blob"]) == dim * 4
                ]
                if valid:
                    ids = np.array([v[0] for v in valid], dtype=np.int64)
                    matrix = np.vstack([v[1] for v in valid])
                    sims = matrix @ qvec
                    top_n = min(sims.size, candidate_limit)
                    idx = np.argpartition(sims, -top_n)[-top_n:]
                    for i in idx:
                        score = float(sims[i])
                        if score > 0.08:
                            vector_scores[int(ids[i])] = score
            except Exception as exc:
                log.warning("Vector similarity failed: %s", exc)

        if not keyword_scores and not vector_scores:
            return []

        candidate_ids = set(keyword_scores) | set(vector_scores)
        placeholders = ",".join("?" for _ in candidate_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT rowid, * FROM items WHERE rowid IN ({placeholders})",
                tuple(candidate_ids),
            ).fetchall()
        items = {int(r["rowid"]): dict(r) for r in rows}

        scored: list[dict[str, Any]] = []
        for rowid in candidate_ids:
            item = items.get(rowid)
            if item is None:
                continue
            if not self._matches_filter(item, source_filter):
                continue
            kw = keyword_scores.get(rowid, 0.0)
            vec = vector_scores.get(rowid, 0.0)
            score = 0.62 * vec + 0.38 * kw if vector_scores else kw
            # Title / filename relevance bonus
            title_l = item["title"].lower()
            path_l = item["file_path"].lower()
            title_hits = sum(1 for t in tokens if t in title_l or t in path_l)
            if tokens:
                score += 0.07 * (title_hits / len(tokens))
            # Mild recency tie-breaker (last 90 days)
            age_days = max(0.0, (time.time() - float(item["timestamp"])) / 86400.0)
            score += 0.02 * math.exp(-age_days / 90.0)
            if kw < 0.05 and vec < 0.14:
                continue
            scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, item in scored[:limit]:
            results.append(self._format_result(item, score, tokens, redact=redact))
        return results

    def recent(
        self,
        *,
        limit: int = 24,
        source_filter: str = "all",
        redact: bool = True,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM items ORDER BY timestamp DESC LIMIT ?", (limit * 3,)).fetchall()
        items = [dict(r) for r in rows if self._matches_filter(dict(r), source_filter)]
        return [self._format_result(item, 0.0, [], redact=redact) for item in items[:limit]]

    @staticmethod
    def _matches_filter(item: dict[str, Any], source_filter: str) -> bool:
        if source_filter in ("all", ""):
            return True
        if source_filter == "screen":
            return item["source_type"] == "screen"
        if source_filter == "documents":
            return item["source_type"] == "file" and Path(item["file_path"]).suffix.lower() not in IMAGE_EXTS
        if source_filter == "images":
            return item["source_type"] == "file" and Path(item["file_path"]).suffix.lower() in IMAGE_EXTS
        return True

    @staticmethod
    def _format_result(item: dict[str, Any], score: float, tokens: list[str], redact: bool = True) -> dict[str, Any]:
        from .guardrails import redact_sensitive

        text = item.get("extracted_text") or ""
        if redact:
            text = redact_sensitive(text)
        snippet, html_snippet = make_snippet(text, tokens)
        thumb = item.get("thumbnail_path")
        thumb_url = f"/thumbnails/{Path(thumb).name}" if thumb and Path(thumb).exists() else None
        try:
            reasons = json.loads(item.get("sensitive_reasons") or "[]")
        except json.JSONDecodeError:
            reasons = []
        return {
            "id": item["id"],
            "source_type": item["source_type"],
            "file_path": item["file_path"],
            "title": item["title"],
            "snippet": snippet,
            "snippet_html": html_snippet,
            "timestamp": item["timestamp"],
            "size_bytes": item["size_bytes"],
            "thumbnail_url": thumb_url,
            "is_sensitive": bool(item["is_sensitive"]),
            "sensitive_reasons": reasons,
            "score": round(float(score), 4),
        }


def make_snippet(text: str, tokens: list[str], max_len: int = 260) -> tuple[str, str]:
    """Produce a plain snippet and an HTML-highlighted snippet."""
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
    if not normalized:
        return "", ""
    lower = normalized.lower()
    start = 0
    hit_pos = None
    for t in tokens:
        pos = lower.find(t)
        if pos != -1 and (hit_pos is None or pos < hit_pos):
            hit_pos = pos
    if hit_pos is not None:
        start = max(0, hit_pos - 70)
        if start > 0:
            space = normalized.find(" ", start)
            start = space + 1 if space != -1 else start
    if len(normalized) > max_len:
        end = min(len(normalized), start + max_len)
        if end < len(normalized):
            cut = normalized.rfind(" ", start, end)
            end = cut if cut > start + max_len // 2 else end
        snippet = normalized[start:end].strip()
        if start > 0:
            snippet = "…" + snippet
        if end < len(normalized):
            snippet += "…"
    else:
        snippet = normalized[start:].strip()

    # Highlight query terms in the escaped snippet.
    escaped = html.escape(snippet)
    if tokens:
        pattern = re.compile(
            "|".join(re.escape(html.escape(t)) for t in sorted(set(tokens), key=len, reverse=True)),
            re.IGNORECASE,
        )
        html_snippet = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)
    else:
        html_snippet = escaped
    return snippet, html_snippet
