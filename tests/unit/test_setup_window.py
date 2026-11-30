import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


def test_setup_window_renders_elevenlabs_and_optional_openrouter_fields(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QApplication, QComboBox, QLabel
    from ui import theme
    from ui.setup_window import SetupWindow

    app = QApplication.instance() or QApplication([])
    window = SetupWindow()
    labels = [label.text() for label in window.findChildren(QLabel)]
    combined = " ".join(labels)

    assert "Welcome to Koe" in labels
    assert "Add your details once" not in combined
    assert "Your name" in labels
    assert "Provider" not in labels
    assert "ElevenLabs API key" in labels
    assert "OpenRouter API key" in labels
    assert "Finish Setup" not in combined
    assert window.findChildren(QComboBox) == []
    assert not hasattr(window, "provider_combo")
    assert window.finish_button.text() == "Finish setup"
    assert window.status_label.isHidden()
    assert window.api_key_input.placeholderText() == "Paste your ElevenLabs API key"
    assert "Speech to Text access only" in combined
    assert window.openrouter_input.placeholderText() == (
        "Optional. Adds structured meeting summaries."
    )
    assert window.findChildren(QLabel, "setupFieldLabel")
    assert all(
        field.mapTo(window, QPoint()).x() == window.name_input.mapTo(window, QPoint()).x()
        for field in (
            window.api_key_input,
            window.openrouter_input,
        )
    )
    assert "https://elevenlabs.io/app/api/api-keys" in combined
    assert "deepgram" not in combined.lower()
    assert "mistral" not in combined.lower()
    assert theme.LINK_COLOR.lower() in combined.lower()

    window.close()
    app.processEvents()


def test_first_run_defaults_have_empty_custom_corrections():
    from paths import config_path, env_path
    from ui.setup_window import write_setup_files

    write_setup_files("Alex", "eleven-key")
    config = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    contents = env_path().read_text(encoding="utf-8")

    assert config["profile"]["user_name"] == "Alex"
    assert "save_markdown" not in config["meeting_options"]
    assert "last_meeting_mode" not in config["meeting_options"]
    assert "provider" not in config["transcription_options"]
    assert config["transcription_options"]["corrections"] == {}
    assert "ELEVENLABS_API_KEY=eleven-key" in contents


def test_first_run_preserves_preloaded_openrouter_key():
    from paths import env_path
    from ui.setup_window import write_setup_files

    env_path().parent.mkdir(parents=True, exist_ok=True)
    env_path().write_text("OPENROUTER_API_KEY=test-summary-key\n", encoding="utf-8")

    write_setup_files("Alex", "eleven-key")
    contents = env_path().read_text(encoding="utf-8")

    assert "ELEVENLABS_API_KEY=eleven-key" in contents
    assert "OPENROUTER_API_KEY=test-summary-key" in contents


def test_finish_setup_validates_and_persists_elevenlabs_key(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt5.QtWidgets import QApplication, QDialog
    from paths import config_path, env_path
    from ui import setup_window

    app = QApplication.instance() or QApplication([])
    validated = []
    monkeypatch.setattr(
        setup_window,
        "validate_elevenlabs_key",
        lambda key: validated.append(key) or (True, ""),
    )

    window = setup_window.SetupWindow()
    window.name_input.setText("Alex")
    window.api_key_input.setText("eleven-key")
    window._finish()

    config = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    assert validated == ["eleven-key"]
    assert "provider" not in config["transcription_options"]
    assert "ELEVENLABS_API_KEY=eleven-key" in env_path().read_text(encoding="utf-8")
    assert window.result() == QDialog.Accepted
    window.close()
    app.processEvents()


def test_elevenlabs_key_validation_uses_batch_scribe_token_endpoint(monkeypatch):
    from ui import setup_window

    captured = {}

    class Response:
        status_code = 200

    def fake_post(url, headers, timeout):
        captured.update(url=url, headers=headers, timeout=timeout)
        return Response()

    monkeypatch.setattr(setup_window.requests, "post", fake_post)

    assert setup_window.validate_elevenlabs_key("test-key") == (True, "")
    assert captured["url"] == (
        "https://api.elevenlabs.io/v1/single-use-token/batch_scribe"
    )
    assert captured["headers"] == {"xi-api-key": "test-key"}


def test_elevenlabs_key_validation_explains_missing_speech_to_text_access(
    monkeypatch,
):
    from ui import setup_window

    class Response:
        status_code = 403

    monkeypatch.setattr(
        setup_window.requests,
        "post",
        lambda url, headers, timeout: Response(),
    )

    valid, message = setup_window.validate_elevenlabs_key("restricted-key")

    assert valid is False
    assert "Speech to Text" in message


def test_setup_window_marks_validation_errors_with_error_state(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt5.QtWidgets import QApplication
    from ui import setup_window

    app = QApplication.instance() or QApplication([])
    window = setup_window.SetupWindow()
    window._finish()

    assert not window.status_label.isHidden()
    assert window.status_label.property("error") is True
    window.close()
    app.processEvents()
