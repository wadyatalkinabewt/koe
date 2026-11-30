import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


def test_lines_carry_date_milliseconds_and_source():
    import debug_log

    debug_log.write("hello", "transcription")
    debug_log.write("plain")

    lines = debug_log.log_path().read_text(encoding="utf-8").splitlines()
    stamp = r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}\]"
    assert re.fullmatch(stamp + r" \[transcription\] hello", lines[0])
    assert re.fullmatch(stamp + r" plain", lines[1])


def test_rotation_keeps_four_dated_backups(monkeypatch):
    import debug_log

    monkeypatch.setattr(debug_log, "MAX_BYTES", 10)
    path = debug_log.log_path()
    for number in range(7):
        debug_log.write(f"message {number} " + "x" * 20)

    backups = sorted(path.parent.glob("debug.log.*"))
    assert [p.name for p in backups] == [f"debug.log.{i}" for i in range(1, 5)]
    assert "message 6" in path.read_text(encoding="utf-8")
    assert "message 5" in (path.parent / "debug.log.1").read_text(encoding="utf-8")
    assert "message 2" in (path.parent / "debug.log.4").read_text(encoding="utf-8")


def test_locked_log_leaves_backups_untouched(monkeypatch):
    import debug_log

    monkeypatch.setattr(debug_log, "MAX_BYTES", 10)
    path = debug_log.log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("live " * 10, encoding="utf-8")
    (path.parent / "debug.log.1").write_text("previous backup", encoding="utf-8")

    def locked(src, dst):
        raise PermissionError("in use by another Koe process")

    monkeypatch.setattr(debug_log.os, "replace", locked)
    debug_log.write("still written")

    assert (path.parent / "debug.log.1").read_text(encoding="utf-8") == "previous backup"
    assert not (path.parent / "debug.log.2").exists()
    assert path.read_text(encoding="utf-8").endswith("still written\n")
