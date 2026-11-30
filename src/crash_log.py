"""Record unhandled exceptions and hard crashes to logs/crash.log.

Koe runs under pythonw, where stderr is None, so without this an unhandled
exception or native fault leaves no trace at all.
"""

import faulthandler
import os
import sys
import threading
import traceback
from datetime import datetime

from paths import logs_dir

_MAX_BYTES = 1024 * 1024
# faulthandler writes to this file descriptor from a signal handler, so the
# file must stay open for the life of the process.
_fault_file = None


def _crash_log_path():
    return logs_dir() / "crash.log"


def _write(label: str, heading: str, text: str) -> None:
    stamp = datetime.now().isoformat(timespec="milliseconds")
    try:
        with open(_crash_log_path(), "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] [{label} pid={os.getpid()}] {heading}\n{text}\n")
    except OSError:
        pass


def install(label: str) -> None:
    """Install process-wide crash logging for one Koe process."""
    global _fault_file
    path = _crash_log_path()
    try:
        if path.exists() and path.stat().st_size > _MAX_BYTES:
            # Fails harmlessly while another Koe process holds the file open.
            os.replace(path, path.with_suffix(".log.1"))
    except OSError:
        pass
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _fault_file = open(path, "a", encoding="utf-8")
        faulthandler.enable(file=_fault_file, all_threads=True)
    except OSError:
        _fault_file = None

    previous_hook = sys.excepthook

    def excepthook(exc_type, exc, tb):
        _write(label, "Unhandled exception", "".join(
            traceback.format_exception(exc_type, exc, tb)
        ))
        if sys.stderr is not None:
            previous_hook(exc_type, exc, tb)

    def thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        thread = args.thread.name if args.thread else "unknown"
        _write(label, f"Unhandled exception in thread {thread}", "".join(
            traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        ))

    # A custom excepthook also stops PyQt5 from aborting the whole tray app on
    # an exception raised inside a Qt slot; the error is logged instead.
    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
