#!/usr/bin/env python3
"""QVX — 100% local, privacy-first semantic file & screen memory engine.

Examples:
    qvx "that file that has passwords in it"
    qvx "PDF invoice from last month"
    qvx index ~/Documents
    qvx exclude ~/Documents/secrets.txt
    qvx ui
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from engine import embeddings, guardrails
from engine.config import DB_PATH
from engine.db import Database
from engine.indexer import Indexer

COMMANDS = {"index", "exclude", "ui", "status", "folders", "screen", "pause", "resume", "scan"}
VIOLET = "\033[38;5;141m"
CYAN = "\033[38;5;81m"
WARN = "\033[38;5;203m"
DIM = "\033[2m"
RESET = "\033[0m"


def _color(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if sys.stdout.isatty() else text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qvx",
        description="Local semantic file & screen memory (no cloud, no telemetry).",
    )
    sub = p.add_subparsers(dest="command")
    idx = sub.add_parser("index", help="Scan and index a folder (or all watched folders)")
    idx.add_argument("folder", nargs="?", help="Folder to watch and index")

    exc = sub.add_parser("exclude", help="Forget a file and exclude it from future scans")
    exc.add_argument("path", help="File or folder to forget/exclude")

    ui = sub.add_parser("ui", help="Launch the local web GUI in a frameless window")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--browser", action="store_true", help="Open in default browser instead of app window")

    sub.add_parser("status", help="Show index and engine status")
    sub.add_parser("pause", help="Pause background indexing")
    sub.add_parser("resume", help="Resume background indexing")
    scan = sub.add_parser("scan", help="Re-scan watched folders")
    scan.add_argument("folder", nargs="?")

    folders = sub.add_parser("folders", help="Manage watched folders")
    folders.add_argument("action", nargs="?", choices=["list", "add", "remove"], default="list")
    folders.add_argument("path", nargs="?")

    screen = sub.add_parser("screen", help="Capture and index a screen image")
    screen.add_argument("path", nargs="?", help="Existing image to ingest (omit to capture screen)")
    return p


def cmd_search(query: str, *, source_type: str = "all", limit: int = 10, as_json: bool = False) -> int:
    db = Database()
    results = db.search(query, source_filter=source_type, limit=limit)
    if as_json:
        print(json.dumps(results, indent=2))
        return 0
    if not results:
        print(_color(f"No matches for “{query}”", DIM))
        if not embeddings.status()["available"]:
            print(_color("Hint: install fastembed to enable natural-language vector search.", DIM))
        return 0
    for i, r in enumerate(results, 1):
        badge = _color("  ⚠ " + " · ".join(r["sensitive_reasons"]), WARN) if r["is_sensitive"] else ""
        print(f"{_color(str(i) + '.', CYAN)} {_color(r['title'], VIOLET)}{badge}")
        print(f"   {_color(r['file_path'], DIM)}")
        if r["snippet"]:
            print(f"   {r['snippet'][:220]}")
        when = time.strftime("%Y-%m-%d", time.localtime(r["timestamp"]))
        print(f"   {_color('score %.2f · %s' % (r['score'], when), DIM)}")
    return 0


def cmd_index(folder: str | None) -> int:
    db = Database()
    indexer = Indexer(db)
    if folder:
        p = Path(folder).expanduser().resolve()
        if not p.is_dir():
            print(f"Not a folder: {p}", file=sys.stderr)
            return 1
        blocked, reason = guardrails.is_excluded(p, db)
        if blocked:
            print(f"Blocked by privacy guardrail: {reason}", file=sys.stderr)
            return 1
        db.add_watched_folder(p)
        count = indexer.scan_folder(p)
        print(f"Indexed {count} item(s) from {p}")
    else:
        count = indexer.scan_watched()
        print(f"Indexed {count} item(s) across watched folders")
    st = db.stats()
    print(f"Total: {st['count']} items, {st['total_bytes'] / 1048576:.1f} MB local footprint")
    return 0


def cmd_scan(folder: str | None) -> int:
    db = Database()
    indexer = Indexer(db)
    if folder:
        p = Path(folder).expanduser().resolve()
        if not p.is_dir():
            print(f"Not a folder: {p}", file=sys.stderr)
            return 1
        count = indexer.scan_folder(p)
        print(f"Scanned {p}: {count} new item(s)")
    else:
        count = indexer.scan_watched()
        print(f"Scanned watched folders: {count} new item(s)")
    return 0


def cmd_exclude(path: str) -> int:
    db = Database()
    p = Path(path).expanduser().resolve()
    guardrails.forget_and_exclude(db, p)
    print(f"Forgotten & excluded: {p}")
    return 0


def cmd_status() -> int:
    db = Database()
    st = db.stats()
    emb = embeddings.status()
    print(f"QVX database:      {DB_PATH}")
    print(f"Indexed items:     {st['count']} ({st['screens']} screen captures)")
    print(f"Privacy-badged:    {st['sensitive']}")
    print(f"Local footprint:   {st['total_bytes'] / 1048576:.1f} MB / {db.get_setting('storage_cap_mb')} MB cap")
    print(f"Watched folders:   {len(db.watched_folders())}")
    print(f"Exclusions:        {len(db.exclusions())}")
    print(f"Embeddings:        {'ONNX (' + emb['model'] + ')' if emb['available'] else 'FTS5 only (' + str(emb['error']) + ')'}")
    print(f"Indexing:          {'PAUSED' if guardrails.is_paused(db) else 'active'}")
    return 0


def cmd_folders(action: str, path: str | None) -> int:
    db = Database()
    if action == "add":
        if not path:
            print("Usage: qvx folders add <path>", file=sys.stderr)
            return 1
        p = Path(path).expanduser().resolve()
        if not p.is_dir():
            print(f"Not a folder: {p}", file=sys.stderr)
            return 1
        db.add_watched_folder(p)
        print(f"Watching: {p}")
        print(f"Indexed {Indexer(db).scan_folder(p)} new item(s)")
    elif action == "remove":
        if not path:
            print("Usage: qvx folders remove <path>", file=sys.stderr)
            return 1
        db.remove_watched_folder(path)
        print(f"Stopped watching: {path}")
    else:
        folders = db.watched_folders()
        if not folders:
            print("No watched folders. Use: qvx folders add <path>")
        for f in folders:
            print(("● " if f["enabled"] else "○ ") + f["path"])
    return 0


def _capture_screen() -> bytes:
    from PIL import ImageGrab

    try:
        img = ImageGrab.grab()
    except Exception:
        # X11/Wayland fallback tools
        import tempfile

        for tool in (["scrot", "-o", "-"], ["import", "-window", "root", "png:-"]):
            try:
                out = subprocess.run(tool, capture_output=True, check=True)
                if out.stdout:
                    return out.stdout
            except (OSError, subprocess.CalledProcessError):
                continue
        tmp = Path(tempfile.gettempdir()) / "qvx_capture.png"
        for cmd in (["gnome-screenshot", "-f", str(tmp)], ["grim", str(tmp)]):
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                data = tmp.read_bytes()
                tmp.unlink(missing_ok=True)
                return data
            except (OSError, subprocess.CalledProcessError):
                continue
        raise RuntimeError("Could not capture screen; pass an image path instead")
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def cmd_screen(path: str | None) -> int:
    data = Path(path).expanduser().resolve().read_bytes() if path else _capture_screen()
    result = Indexer(Database()).index_screen(data, name=Path(path).name if path else None)
    print(f"Indexed screen: {result['file_path']}")
    if result["is_sensitive"]:
        print(_color("  ⚠ Privacy badge: " + " · ".join(json.loads(result["sensitive_reasons"])), WARN))
    return 0


def cmd_ui(host: str, port: int, browser: bool) -> int:
    import uvicorn

    from engine.server import create_app

    db = Database()
    app = create_app(db=db)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="qvx-server", daemon=True)
    thread.start()

    url = f"http://{host}:{port}/"
    for _ in range(60):
        if server.started or server.should_exit:
            break
        time.sleep(0.1)
    if server.should_exit:
        print("QVX server failed to start", file=sys.stderr)
        return 1

    print(f"QVX running locally at {url}  (Ctrl+C to quit)")

    has_display = sys.platform == "win32" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    opened_window = False
    if not browser and has_display:
        try:
            import webview  # type: ignore

            window = webview.create_window(
                "QVX — Local Memory",
                url,
                frameless=True,
                easy_drag=True,
                min_size=(780, 560),
                background_color="#0b0d12",
            )
            webview.start()
            opened_window = True
        except Exception as exc:
            print(f"Frameless window unavailable ({exc}); opening browser instead.")
    if not opened_window:
        webbrowser.open(url)
        try:
            while not server.should_exit:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass

    server.should_exit = True
    thread.join(timeout=3)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        if args_list and args_list[0] in COMMANDS:
            args = build_parser().parse_args(args_list)
            if args.command == "index":
                return cmd_index(args.folder)
            if args.command == "exclude":
                return cmd_exclude(args.path)
            if args.command == "ui":
                return cmd_ui(args.host, args.port, args.browser)
            if args.command == "status":
                return cmd_status()
            if args.command == "pause":
                guardrails.set_paused(Database(), True)
                print("Indexing paused")
                return 0
            if args.command == "resume":
                guardrails.set_paused(Database(), False)
                print("Indexing resumed")
                return 0
            if args.command == "scan":
                return cmd_scan(args.folder)
            if args.command == "folders":
                return cmd_folders(args.action, args.path)
            if args.command == "screen":
                return cmd_screen(args.path)
            return 0

        qp = argparse.ArgumentParser(prog="qvx", description="Semantic search your local files & screens.")
        qp.add_argument("query", nargs="*", help="Natural-language query")
        qp.add_argument("--type", choices=["all", "documents", "images", "screen"], default="all")
        qp.add_argument("--limit", type=int, default=10)
        qp.add_argument("--json", action="store_true", help="Output JSON")
        q = qp.parse_args(args_list)
        query = " ".join(q.query).strip()
        if not query:
            qp.print_help()
            return 0
        return cmd_search(query, source_type=q.type, limit=q.limit, as_json=q.json)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"qvx: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
