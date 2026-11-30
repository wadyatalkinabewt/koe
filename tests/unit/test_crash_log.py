import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


def test_unhandled_exceptions_are_written_to_crash_log(monkeypatch):
    import faulthandler

    import crash_log
    from paths import logs_dir

    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "stderr", None)
    crash_log.install("tray")
    try:
        try:
            raise ValueError("slot blew up")
        except ValueError:
            sys.excepthook(*sys.exc_info())

        worker = threading.Thread(
            target=lambda: (_ for _ in ()).throw(KeyError("worker blew up")),
            name="worker",
        )
        worker.start()
        worker.join()
    finally:
        faulthandler.disable()
        crash_log._fault_file.close()

    text = (logs_dir() / "crash.log").read_text(encoding="utf-8")
    assert "[tray pid=" in text
    assert "ValueError: slot blew up" in text
    assert "Unhandled exception in thread worker" in text
    assert "worker blew up" in text
