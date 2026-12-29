"""Local-only FastAPI server backing the QVX frosted-glass UI."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import embeddings, guardrails
from .config import DATA_DIR, THUMBS_DIR
from .db import Database
from .indexer import Indexer

log = logging.getLogger("qvx.server")

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


def create_app(db: Database | None = None, indexer: Indexer | None = None) -> FastAPI:
    db = db or Database()
    indexer = indexer or Indexer(db)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        indexer.start()
        try:
            yield
        finally:
            indexer.stop()

    app = FastAPI(title="QVX", version="0.1.0", lifespan=lifespan)
    app.state.db = db
    app.state.indexer = indexer

    # ------------------------------------------------------------------
    # Search & status
    # ------------------------------------------------------------------

    @app.get("/api/search")
    def api_search(
        q: str = Query(default=""),
        type: str = Query(default="all"),
        limit: int = Query(default=24, ge=1, le=100),
    ) -> dict[str, Any]:
        results = db.search(q, source_filter=type, limit=limit)
        return {"query": q, "count": len(results), "results": results}

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        stats = db.stats()
        return {
            **stats,
            "home": str(Path.home()),
            "paused": guardrails.is_paused(db),
            "indexer_running": indexer.running,
            "embeddings": embeddings.status(),
            "watched_folders": len(db.watched_folders()),
            "exclusions": len(db.exclusions()),
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return {
            "settings": db.all_settings(),
            "watched_folders": db.watched_folders(),
            "exclusions": db.exclusions(),
            "status": db.stats(),
            "paused": guardrails.is_paused(db),
            "embeddings": embeddings.status(),
        }

    @app.post("/api/settings")
    def api_update_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if "storage_cap_mb" in payload:
            cap = float(payload["storage_cap_mb"])
            if not (1 <= cap <= 100_000):
                raise HTTPException(400, "storage_cap_mb must be between 1 and 100000")
            db.set_setting("storage_cap_mb", cap)
            guardrails.enforce_storage_cap(db)
        if "paused" in payload:
            guardrails.set_paused(db, bool(payload["paused"]))
        if "auto_index" in payload:
            db.set_setting("auto_index", bool(payload["auto_index"]))
        return {"ok": True, "settings": db.all_settings()}

    # ------------------------------------------------------------------
    # Watched folders
    # ------------------------------------------------------------------

    @app.post("/api/folders")
    def api_add_folder(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw = str(payload.get("path", "")).strip()
        if not raw:
            raise HTTPException(400, "path is required")
        p = Path(raw).expanduser().resolve()
        if not p.is_dir():
            raise HTTPException(400, f"Not a folder: {p}")
        blocked, reason = guardrails.is_excluded(p, db)
        if blocked and not guardrails.is_explicitly_allowed(p, db):
            raise HTTPException(403, f"Blocked by privacy guardrail: {reason}")
        db.add_watched_folder(p, recursive=bool(payload.get("recursive", True)))
        indexer.scan_folder(p, recursive=bool(payload.get("recursive", True)))
        return {"ok": True, "watched_folders": db.watched_folders()}

    @app.delete("/api/folders")
    def api_remove_folder(path: str = Query(...)) -> dict[str, Any]:
        db.remove_watched_folder(path)
        return {"ok": True, "watched_folders": db.watched_folders()}

    @app.post("/api/scan")
    def api_scan(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        folder = payload.get("folder")
        count = indexer.scan_folder(folder, force=bool(payload.get("force", False))) if folder else indexer.scan_watched(
            force=bool(payload.get("force", False))
        )
        return {"ok": True, "indexed": count, "status": db.stats()}

    # ------------------------------------------------------------------
    # Exclusions & privacy actions
    # ------------------------------------------------------------------

    @app.post("/api/exclusions")
    def api_exclude(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw = str(payload.get("path", "")).strip()
        if not raw:
            raise HTTPException(400, "path is required")
        p = Path(raw).expanduser().resolve()
        guardrails.forget_and_exclude(db, p, reason=str(payload.get("reason") or "User excluded"))
        return {"ok": True, "exclusions": db.exclusions()}

    @app.delete("/api/exclusions")
    def api_unexclude(path: str = Query(...)) -> dict[str, Any]:
        db.remove_exclusion(path)
        return {"ok": True, "exclusions": db.exclusions()}

    @app.post("/api/allow")
    def api_allow(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw = str(payload.get("path", "")).strip()
        if not raw:
            raise HTTPException(400, "path is required")
        guardrails.allow_path(db, raw)
        return {"ok": True, "settings": db.all_settings()}

    @app.post("/api/open")
    def api_open(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw = str(payload.get("path", "")).strip()
        target = str(payload.get("target", "file"))
        p = Path(raw).expanduser().resolve()
        if target == "folder":
            p = p if p.is_dir() else p.parent
        if not p.exists():
            raise HTTPException(404, f"Path not found: {p}")
        try:
            if sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p)])
        except Exception as exc:
            raise HTTPException(500, f"Could not open {p}: {exc}") from exc
        return {"ok": True, "path": str(p)}

    # ------------------------------------------------------------------
    # Screen capture ingestion
    # ------------------------------------------------------------------

    @app.post("/api/screen")
    async def api_screen(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(400, "Empty image")
        result = indexer.index_screen(data, name=file.filename or "screen.png")
        return {"ok": True, "item": result}

    @app.get("/thumbnails/{name}")
    def api_thumbnail(name: str):
        safe = Path(name).name
        path = THUMBS_DIR / safe
        if not path.is_file():
            raise HTTPException(404, "Thumbnail not found")
        return FileResponse(path, media_type="image/webp")

    if UI_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

        @app.get("/")
        def index_page():
            return FileResponse(UI_DIR / "index.html", media_type="text/html")

    return app


app = create_app()
