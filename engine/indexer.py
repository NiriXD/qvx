"""Background folder scanner, file watcher, and content extractor.

Supported content:
  * PDFs (pypdf, capped page/character budget)
  * Markdown, plain text, and source code files
  * Images (RapidOCR on-device text extraction + WebP thumbnails via Pillow)
  * Screen captures ingested as source_type='screen'

Uses OS filesystem events via ``watchdog`` when available, with a lightweight
polling fallback so the engine works out-of-the-box on Windows and Linux.
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Iterable

from . import embeddings, guardrails
from .config import DATA_DIR, DEFAULT_EMBEDDING_MODEL, IMAGE_EXTS, TEXT_EXTS

log = logging.getLogger("qvx.indexer")

PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = PDF_EXTS | TEXT_EXTS | IMAGE_EXTS
SCREENS_DIR = DATA_DIR / "screens"
SCREENS_DIR.mkdir(parents=True, exist_ok=True)

MAX_PDF_PAGES = 60
MAX_OCR_PIXELS = 1600 * 1600


def _item_id(path: str | Path, source_type: str) -> str:
    return hashlib.sha256(f"{source_type}\0{Path(path).expanduser().resolve()}".encode()).hexdigest()[:24]


def _clean_text(text: str, max_chars: int) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:max_chars]


class Indexer:
    """Background scanner and watcher for watched folders."""

    def __init__(self, db, model_name: str | None = None):
        from .db import Database

        self.db: Database = db
        self.model_name = model_name or db.get_setting("embedding_model") or DEFAULT_EMBEDDING_MODEL
        self._stop = threading.Event()
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._queued: set[tuple[str, str]] = set()
        self._queued_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._observer = None
        self._ocr = None
        self._ocr_lock = threading.Lock()
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._stop.clear()
        self._running = True
        worker = threading.Thread(target=self._worker_loop, name="qvx-worker", daemon=True)
        worker.start()
        self._threads.append(worker)

        watcher = threading.Thread(target=self._watch_loop, name="qvx-watcher", daemon=True)
        watcher.start()
        self._threads.append(watcher)

        starter = threading.Thread(target=self.scan_watched, name="qvx-initial-scan", daemon=True)
        starter.start()
        self._threads.append(starter)

        # If the embedding model changed, re-embed existing items in the background.
        if self.db.get_setting("embedding_model") != self.model_name:
            self.db.set_setting("embedding_model", self.model_name)
            reembed = threading.Thread(target=self.reembed_all, name="qvx-reembed", daemon=True)
            reembed.start()
            self._threads.append(reembed)
        log.info("Indexer started")

    def stop(self) -> None:
        self._stop.set()
        self._running = False
        self._queue.put(None)
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=3)
            except Exception:
                pass
            self._observer = None
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2)
        self._threads.clear()
        log.info("Indexer stopped")

    @property
    def running(self) -> bool:
        return self._running

    def enqueue(self, path: str | Path, source_type: str = "file") -> None:
        if guardrails.is_paused(self.db) or self._stop.is_set():
            return
        key = (str(Path(path).expanduser().resolve()), source_type)
        with self._queued_lock:
            if key in self._queued:
                return
            self._queued.add(key)
        self._queue.put(key)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                break
            path, source_type = item
            with self._queued_lock:
                self._queued.discard((path, source_type))
            # Coalesce bursts of filesystem events (e.g. file saves).
            time.sleep(0.25)
            if guardrails.is_paused(self.db):
                continue
            try:
                self.index_path(path, source_type=source_type)
            except Exception as exc:
                log.debug("Could not index %s: %s", path, exc)
            finally:
                self._queue.task_done()

    # ------------------------------------------------------------------
    # Folder scanning & watching
    # ------------------------------------------------------------------

    def watched_paths(self) -> list[tuple[str, bool]]:
        return [(f["path"], bool(f["recursive"])) for f in self.db.watched_folders() if f["enabled"]]

    def scan_watched(self, force: bool = False) -> int:
        total = 0
        for folder, recursive in self.watched_paths():
            total += self.scan_folder(folder, recursive=recursive, force=force)
        return total

    def scan_folder(
        self,
        folder: str | Path,
        *,
        recursive: bool = True,
        force: bool = False,
    ) -> int:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir() or guardrails.is_paused(self.db):
            return 0
        blocked, reason = guardrails.is_excluded(root, self.db)
        if blocked:
            log.info("Skipping watched folder %s: %s", root, reason)
            return 0

        indexed = 0
        max_bytes = float(self.db.get_setting("max_file_mb", 25)) * 1024 * 1024
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if self._stop.is_set() or guardrails.is_paused(self.db):
                break
            dirnames[:] = [
                d for d in dirnames
                if d not in guardrails.BLOCKED_DIR_NAMES
                and not self._skip_dir(Path(dirpath) / d)
            ]
            if not recursive:
                dirnames[:] = []
            for fname in filenames:
                if self._stop.is_set():
                    break
                p = Path(dirpath) / fname
                if p.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                try:
                    if p.stat().st_size > max_bytes:
                        continue
                except OSError:
                    continue
                try:
                    if self.index_path(p, force=force):
                        indexed += 1
                except Exception as exc:
                    log.debug("Index error %s: %s", p, exc)
        guardrails.enforce_storage_cap(self.db)
        return indexed

    def _skip_dir(self, path: Path) -> bool:
        blocked, _ = guardrails.is_excluded(path, self.db)
        return blocked

    def _watch_loop(self) -> None:
        """Use watchdog OS events if installed; otherwise poll periodically."""
        if self._start_watchdog():
            while not self._stop.is_set():
                time.sleep(1.0)
            return
        # Polling fallback
        known: dict[str, tuple[float, int]] = {}
        while not self._stop.is_set():
            try:
                current: dict[str, tuple[float, int]] = {}
                for folder, recursive in self.watched_paths():
                    root = Path(folder).expanduser().resolve()
                    if not root.is_dir():
                        continue
                    walk = os.walk(root) if recursive else [next(os.walk(root))]
                    for dirpath, dirnames, filenames in walk:
                        dirnames[:] = [
                            d for d in dirnames
                            if d not in guardrails.BLOCKED_DIR_NAMES and not self._skip_dir(Path(dirpath) / d)
                        ]
                        for fname in filenames:
                            p = Path(dirpath) / fname
                            if p.suffix.lower() not in SUPPORTED_EXTS:
                                continue
                            try:
                                st = p.stat()
                            except OSError:
                                continue
                            current[str(p)] = (st.st_mtime, st.st_size)
                if known:
                    for old in set(known) - set(current):
                        self.remove_path(old)
                    for p, sig in current.items():
                        if known.get(p) != sig:
                            self.enqueue(p)
                known = current
            except Exception as exc:
                log.debug("Poll scan error: %s", exc)
            self._stop.wait(4.0)

    def _start_watchdog(self) -> bool:
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            return False

        indexer = self

        class Handler(FileSystemEventHandler):
            def on_created(self, event):
                if not event.is_directory:
                    indexer.enqueue(event.src_path)

            def on_modified(self, event):
                if not event.is_directory:
                    indexer.enqueue(event.src_path)

            def on_deleted(self, event):
                if not event.is_directory:
                    indexer.remove_path(event.src_path)

            def on_moved(self, event):
                if not event.is_directory:
                    indexer.remove_path(event.src_path)
                    indexer.enqueue(event.dest_path)

        try:
            observer = Observer()
            handler = Handler()
            for folder, recursive in self.watched_paths():
                root = Path(folder).expanduser().resolve()
                if root.is_dir() and not guardrails.is_excluded(root, self.db)[0]:
                    observer.schedule(handler, str(root), recursive=recursive)
            observer.start()
            self._observer = observer
            return True
        except Exception as exc:
            log.warning("watchdog observer unavailable (%s); using polling", exc)
            return False

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_path(
        self,
        path: str | Path,
        *,
        source_type: str = "file",
        force: bool = False,
    ) -> bool:
        p = Path(path).expanduser().resolve()
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
            return False
        blocked, reason = guardrails.is_excluded(p, self.db)
        if blocked:
            log.debug("Guardrail excluded %s (%s)", p, reason)
            return False

        try:
            st = p.stat()
        except OSError:
            return False
        max_bytes = float(self.db.get_setting("max_file_mb", 25)) * 1024 * 1024
        if st.st_size > max_bytes:
            return False

        mtime = st.st_mtime
        if not force and self.db.item_mtime(p, source_type) == round(mtime, 3):
            return False

        ext = p.suffix.lower()
        max_chars = int(self.db.get_setting("max_text_chars", 200_000))
        thumb_path: str | None = None
        fn_reason = guardrails.filename_sensitive_reason(p.name)

        if fn_reason:
            # Filename alone is enough: never read, store, or thumbnail contents.
            text = ""
            reasons = [fn_reason]
        else:
            if ext in PDF_EXTS:
                text = self._extract_pdf(p, max_chars)
            elif ext in IMAGE_EXTS:
                text = self._extract_image(p)
                thumb_path = self._make_thumbnail(p)
            else:
                text = self._extract_text(p, max_chars)
            reasons = guardrails.detect_sensitive_content(text, p.name)

        title = p.name
        embed_input = f"{p.stem.replace('_', ' ').replace('-', ' ')} {p.parent.name}\n{text[:int(self.db.get_setting('max_embed_chars', 6000))]}"
        vec = embeddings.embed_one(embed_input, model_name=self.model_name)
        blob = vec.tobytes() if vec is not None else None

        self.db.upsert_item(
            id=_item_id(p, source_type),
            source_type=source_type,
            file_path=p,
            title=title,
            extracted_text=text,
            timestamp=time.time(),
            mtime=round(mtime, 3),
            size_bytes=st.st_size,
            thumbnail_path=thumb_path,
            embedding_blob=blob,
            embedding_model=self.model_name if blob else None,
            is_sensitive=bool(reasons),
            sensitive_reasons=reasons,
        )
        guardrails.enforce_storage_cap(self.db)
        return True

    def index_screen(self, image: bytes | str | Path, name: str | None = None) -> dict:
        """Persist and index a screen capture as source_type='screen'."""
        if isinstance(image, (str, Path)):
            src = Path(image).expanduser().resolve()
            data = src.read_bytes()
            default_name = name or f"screen_{int(time.time())}{src.suffix.lower() or '.png'}"
        else:
            data = bytes(image)
            default_name = name or f"screen_{int(time.time())}.png"

        dest = SCREENS_DIR / Path(default_name).name
        if dest.suffix.lower() not in IMAGE_EXTS:
            dest = dest.with_suffix(".png")
        dest.write_bytes(data)
        self.index_path(dest, source_type="screen", force=True)
        item = self.db.get_item(dest, "screen") or {}
        return {
            "id": item.get("id"),
            "file_path": str(dest),
            "title": item.get("title", dest.name),
            "is_sensitive": bool(item.get("is_sensitive", False)),
            "sensitive_reasons": item.get("sensitive_reasons", "[]"),
        }

    def remove_path(self, path: str | Path) -> None:
        p = str(Path(path).expanduser().resolve())
        for thumb in self.db.delete_item(p):
            try:
                Path(thumb).unlink(missing_ok=True)
            except OSError:
                pass

    def reembed_all(self) -> int:
        """Recompute embeddings for items using an older/missing model."""
        rows = self.db.items_without_embedding(self.model_name)
        done = 0
        for row in rows:
            if self._stop.is_set() or guardrails.is_paused(self.db):
                break
            text = f"{Path(row['file_path']).stem.replace('_', ' ')} {Path(row['file_path']).parent.name}\n{row['extracted_text'][:6000]}"
            vec = embeddings.embed_one(text, model_name=self.model_name)
            if vec is None:
                break
            self.db.upsert_item(
                id=row["id"],
                source_type=row["source_type"],
                file_path=row["file_path"],
                title=row["title"],
                extracted_text=row["extracted_text"],
                timestamp=row["timestamp"],
                mtime=row["mtime"],
                size_bytes=row["size_bytes"],
                thumbnail_path=row["thumbnail_path"],
                embedding_blob=vec.tobytes(),
                embedding_model=self.model_name,
                is_sensitive=bool(row["is_sensitive"]),
                sensitive_reasons=row["sensitive_reasons"],
            )
            done += 1
        return done

    # ------------------------------------------------------------------
    # Extractors
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(path: Path, max_chars: int) -> str:
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                raw = path.read_text(encoding=encoding)
                return _clean_text(raw, max_chars)
            except UnicodeDecodeError:
                continue
            except OSError:
                return ""
        try:
            return _clean_text(path.read_bytes().decode("utf-8", errors="replace"), max_chars)
        except OSError:
            return ""

    @staticmethod
    def _extract_pdf(path: Path, max_chars: int) -> str:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pieces: list[str] = []
            for page in reader.pages[:MAX_PDF_PAGES]:
                try:
                    pieces.append(page.extract_text() or "")
                except Exception:
                    continue
                if sum(len(p) for p in pieces) >= max_chars:
                    break
            return _clean_text("\n".join(pieces), max_chars)
        except Exception as exc:
            log.debug("PDF extraction failed for %s: %s", path, exc)
            return ""

    def _get_ocr(self):
        with self._ocr_lock:
            if self._ocr is None:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr = RapidOCR()
            return self._ocr

    def _extract_image(self, path: Path) -> str:
        try:
            from PIL import Image, ImageOps

            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                w, h = img.size
                scale = min(1.0, (MAX_OCR_PIXELS / max(1, w * h)) ** 0.5)
                if scale < 1.0:
                    img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
                import numpy as np

                arr = np.asarray(img.convert("RGB"))
                result, _ = self._get_ocr()(arr)
            if not result:
                return ""
            return _clean_text("\n".join(item[1] for item in result if len(item) > 1), 40_000)
        except Exception as exc:
            log.debug("OCR failed for %s: %s", path, exc)
            return ""

    def _make_thumbnail(self, path: Path) -> str | None:
        try:
            from PIL import Image, ImageOps

            max_px = int(self.db.get_setting("max_thumbnail_px", 320))
            name = hashlib.sha256(str(path).encode()).hexdigest()[:24] + ".webp"
            out = DATA_DIR / "thumbnails" / name
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
                img.save(out, format="WEBP", quality=72, method=4)
            return str(out)
        except Exception as exc:
            log.debug("Thumbnail failed for %s: %s", path, exc)
            return None
