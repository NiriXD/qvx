"""Privacy and security guardrails for QVX.

Nothing leaves the machine, but local indexing still needs boundaries:
  * Never index SSH keys, .env files, browser credential databases, or
    password manager vaults unless the user explicitly allows them.
  * Flag indexed content that contains API keys, passwords or private keys.
  * Redact secrets in search snippets.
  * One-click "Forget / Exclude" to purge an item and prevent re-indexing.
  * Configurable storage cap and pause/resume switch.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .config import DEFAULTS

if TYPE_CHECKING:
    from .db import Database

log = logging.getLogger("qvx.guardrails")

# Directories never walked, unless explicitly allowed by the user.
BLOCKED_DIR_NAMES = {
    ".ssh", ".gnupg", ".gpg", ".aws", ".kube", ".docker", ".config/gpg",
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".cache",
    ".npm", ".pnpm-store", ".cargo", ".rustup", ".gradle", ".m2",
    "system32", "syswow64",
}

# Sensitive vault / credential directories (cross-platform substrings).
SENSITIVE_DIR_MARKERS = (
    "user data",            # Chrome / Edge / Brave profiles
    "mozilla/firefox",
    "firefox/profiles",
    "1password", "keepass", "bitwarden", "dashlane", "lastpass",
    "password manager", "keychains", "login.keychain-db",
    "microsoft/credentials", "credential manager",
)

# Sensitive filenames and extensions.
SENSITIVE_FILE_PATTERNS = (
    r"^\.env(?:\..+)?$",
    r"^id_(?:rsa|ed25519|ecdsa|dsa)(?:\.pub)?$",
    r"\.(?:pem|key|p12|pfx|kdbx|kdb|ovpn|keychain|keychain-db)$",
    r"^(?:credentials|secrets|secret|service[-_]account[-_].*|application_default_credentials)\.json$",
    r"^(?:\.netrc|\.npmrc|\.pypirc|\.htpasswd|passwd|shadow|auth\.json|token\.json)$",
    r"^(?:login data|login data[-_].*|cookies|cookies[-_].*|web data|history|places\.sqlite|signons\.sqlite|key[34]\.db|logins\.json|cookies\.sqlite)$",
    r"^1password.*",
    r"^keepass.*",
)

BROWSER_FILE_NAMES = {
    "login data", "cookies", "web data", "history", "places.sqlite",
    "signons.sqlite", "logins.json", "cookies.sqlite", "key3.db", "key4.db",
    "local storage", "session storage", "indexeddb",
}

# Content detectors -> (label, regex, group index of the secret value, 0 = whole match)
SECRET_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("API key", re.compile(r"\b(?:sk-(?:proj-)?|rk-)[A-Za-z0-9_-]{20,}\b"), 0),
    ("API key", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"), 0),
    ("API key", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), 0),
    ("API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), 0),
    ("API key", re.compile(r"\b(?:sk|rk)_(?:test|live)_[A-Za-z0-9]{20,}\b"), 0),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("Private key", re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC |DSA |PGP )?PRIVATE KEY-----"), 0),
    ("Token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), 0),
    (
        "Password / credential",
        re.compile(
            r"(?i)\b(password|passwd|pwd|api[_\s-]?key|secret|access[_\s-]?token|"
            r"auth[_\s-]?token|client[_\s-]?secret|private[_\s-]?key)\b"
            r"(\s*[:=]\s*)(?:\"?)([^\s\"';,#]{4,})"
        ),
        3,
    ),
    ("Credential URL", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@[^\s]+", re.I), 0),
]

# Filename keywords that mark a file sensitive on their own, without reading
# or indexing its contents. Ambiguous short words ("auth", "key", "pin",
# "totp", "2fa") match whole filename tokens; unambiguous words also match
# inside compound names like "mypassword.txt" or "apiKeys.json".
STRONG_FILENAME_WORDS = {
    "password", "passwords", "passwd", "pwd", "secret", "secrets",
    "token", "tokens", "recovery", "credential", "credentials",
    "apikey", "apikeys", "passkey", "passkeys",
}
BOUNDARY_FILENAME_WORDS = {"auth", "key", "keys", "pin", "totp", "2fa", "mfa", "otp"}
FILENAME_WORD_RE = re.compile(r"[A-Za-z0-9]+")

SENSITIVE_FILENAME_BADGE = "Sensitive · filename match"

_REDACTED = "••••••"


def _norm(path: str | Path) -> str:
    try:
        return str(Path(path).expanduser().resolve()).replace("\\", "/").casefold()
    except OSError:
        return str(path).replace("\\", "/").casefold()


def _allowed_paths(db: "Database") -> set[str]:
    items = db.get_setting("allowed_paths", [])
    if not isinstance(items, list):
        return set()
    return {_norm(p) for p in items if isinstance(p, str)}


def is_explicitly_allowed(path: str | Path, db: "Database") -> bool:
    """True if the user explicitly allowed this path (or one of its parents)."""
    target = _norm(path)
    for allowed in _allowed_paths(db):
        if target == allowed or target.startswith(allowed.rstrip("/") + "/"):
            return True
    return False


def is_user_excluded(path: str | Path, db: "Database") -> str | None:
    """Return the exclusion reason if path (or an ancestor) is user-excluded."""
    target = _norm(path)
    for row in db.exclusions(auto=False):
        excluded = _norm(row["path"])
        if target == excluded or target.startswith(excluded.rstrip("/") + "/"):
            return row["reason"]
    return None


def auto_exclusion_reason(path: str | Path) -> str | None:
    """Return a human-readable reason if a path matches automatic privacy rules."""
    p = Path(path).expanduser()
    parts = [part.casefold() for part in p.parts]
    lower = str(p).replace("\\", "/").casefold()
    name = p.name.casefold()

    for part in parts:
        if part in BLOCKED_DIR_NAMES:
            return f"Sensitive/system directory ({part})"
    for marker in SENSITIVE_DIR_MARKERS:
        if marker in lower:
            return f"Sensitive folder ({marker})"

    if name in BROWSER_FILE_NAMES:
        return "Browser profile / credential database"
    for pattern in SENSITIVE_FILE_PATTERNS:
        if re.search(pattern, name):
            return "Sensitive credential file"

    # Browser profile subdirectories on Windows and Linux.
    if "user data" in lower and any(x in parts for x in ("default", "profile 1", "profile 2", "guest profile")):
        return "Browser profile"
    return None


def is_excluded(path: str | Path, db: "Database") -> tuple[bool, str]:
    """Decide whether a path should be skipped by the indexer.

    Precedence: explicit user exclusion > explicit allow > automatic rules.
    """
    user_reason = is_user_excluded(path, db)
    if user_reason:
        return True, user_reason
    if is_explicitly_allowed(path, db):
        return False, ""
    reason = auto_exclusion_reason(path)
    if reason:
        return True, reason
    return False, ""


def filename_sensitive_reason(filename: str) -> str | None:
    """Return a privacy badge if the filename itself signals secrets.

    Case-insensitive, camelCase- and delimiter-aware, so ``Passwords.txt``,
    ``myPassword.md``, ``authToken.json``, ``2FA_backup.txt``, and
    ``api-keys.txt`` all match while ``author.txt`` and ``keyboard.md`` do not.
    """
    raw = Path(filename).name
    lower = raw.casefold()
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw)
    tokens = {t.casefold() for t in FILENAME_WORD_RE.findall(spaced)}
    tokens |= {t.casefold() for t in FILENAME_WORD_RE.findall(raw)}
    if tokens & (STRONG_FILENAME_WORDS | BOUNDARY_FILENAME_WORDS):
        return SENSITIVE_FILENAME_BADGE
    if any(word in lower for word in STRONG_FILENAME_WORDS):
        return SENSITIVE_FILENAME_BADGE
    return None


def detect_sensitive_content(text: str, filename: str = "") -> list[str]:
    """Return unique privacy warning labels for text and/or filename."""
    reasons: list[str] = []
    fn_reason = filename_sensitive_reason(filename)
    if fn_reason:
        reasons.append(fn_reason)
    auto = auto_exclusion_reason(filename)
    if auto:
        reasons.append(auto)
    for label, pattern, _ in SECRET_PATTERNS:
        if label not in reasons and pattern.search(text or ""):
            reasons.append(label)
    return reasons


def redact_sensitive(text: str) -> str:
    """Mask detected secrets while preserving surrounding queryable words."""
    if not text:
        return text
    out = text
    for _, pattern, value_group in SECRET_PATTERNS:
        if value_group == 0:
            out = pattern.sub(_REDACTED, out)
        else:
            def _mask(m: re.Match[str], g: int = value_group) -> str:
                prefix = m.group(0)[: m.start(g) - m.start(0)]
                return prefix + _REDACTED

            out = pattern.sub(_mask, out)
    return out


def forget_and_exclude(db: "Database", path: str | Path, reason: str = "User excluded") -> int:
    """Purge indexed data for a path and add it to the exclusion list."""
    thumbs = db.delete_item(path)
    for thumb in thumbs:
        try:
            Path(thumb).unlink(missing_ok=True)
        except OSError:
            pass
    db.add_exclusion(path, reason=reason, auto=False)
    return len(thumbs) or 1


def allow_path(db: "Database", path: str | Path) -> None:
    """Explicitly allow a sensitive path to be indexed."""
    p = str(Path(path).expanduser().resolve())
    db.remove_exclusion(p)
    allowed = list(db.get_setting("allowed_paths", []))
    if not isinstance(allowed, list):
        allowed = []
    if p not in allowed:
        allowed.append(p)
    db.set_setting("allowed_paths", allowed)


def is_paused(db: "Database") -> bool:
    return bool(db.get_setting("paused", DEFAULTS["paused"]))


def set_paused(db: "Database", paused: bool) -> None:
    db.set_setting("paused", bool(paused))


def enforce_storage_cap(db: "Database", cap_mb: float | None = None) -> int:
    """Delete oldest indexed items until total footprint is under the cap.

    Returns the number of items removed.
    """
    cap = cap_mb if cap_mb is not None else float(db.get_setting("storage_cap_mb", DEFAULTS["storage_cap_mb"]))
    cap_bytes = max(1, int(float(cap) * 1024 * 1024))
    stats = db.stats()
    if stats["total_bytes"] <= cap_bytes:
        return 0

    removed = 0
    for item in db.oldest_items(500):
        if stats["total_bytes"] <= cap_bytes:
            break
        thumbs = db.delete_item(item["file_path"], item["source_type"])
        for thumb in thumbs:
            try:
                Path(thumb).unlink(missing_ok=True)
            except OSError:
                pass
        stats = db.stats()
        removed += 1
    if removed:
        log.info("Storage cap enforced: removed %d oldest item(s)", removed)
    return removed
