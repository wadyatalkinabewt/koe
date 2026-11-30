"""The one writer for Koe's logs/debug.log.

Several processes append to the same file: the tray, Scribe and transcribe
windows, and the phone-call watcher (through transcription.py). Each line is
opened, appended and closed, so no process holds the file between writes.
"""

import os
from datetime import datetime
from pathlib import Path

from paths import logs_dir

MAX_BYTES = 1024 * 1024
BACKUPS = 4  # debug.log.1 (newest) .. debug.log.4 (oldest)


def log_path() -> Path:
    # Resolved per call so a runtime-directory override is always honoured.
    return logs_dir() / "debug.log"


def _rotate_if_needed(path: Path) -> None:
    try:
        if path.stat().st_size <= MAX_BYTES:
            return
    except OSError:
        return
    # Move the live file aside first. If another process has it open (Windows
    # refuses the rename), stop here and leave every backup untouched; the
    # next write tries again.
    rotating = path.with_name(path.name + ".rotating")
    if not rotating.exists():  # else: finish an interrupted rotation first
        try:
            os.replace(path, rotating)
        except OSError:
            return
    try:
        for index in range(BACKUPS - 1, 0, -1):
            older = path.with_name(f"{path.name}.{index}")
            if older.exists():
                os.replace(older, path.with_name(f"{path.name}.{index + 1}"))
        os.replace(rotating, path.with_name(f"{path.name}.1"))
    except OSError:
        # Never lose the moved-aside log; it is renamed again next rotation.
        pass


def write(message: str, source: str | None = None) -> None:
    """Append one dated, millisecond-stamped line. Never raises."""
    stamp = datetime.now().isoformat(sep=" ", timespec="milliseconds")
    prefix = f"[{source}] " if source else ""
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_if_needed(path)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {prefix}{message}\n")
    except Exception:
        pass
