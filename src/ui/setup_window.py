"""First-run GUI onboarding for an installed Koe application."""

from __future__ import annotations

import os

import requests
import yaml
from dotenv import dotenv_values
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QGuiApplication, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from compat import apply_window_icon, enable_dark_titlebar
from paths import app_data_dir, config_path, env_path, resource_path, setup_marker_path
from ui import theme

ELEVENLABS_BATCH_SCRIBE_TOKEN_URL = (
    "https://api.elevenlabs.io/v1/single-use-token/batch_scribe"
)
ELEVENLABS_API_KEYS_URL = "https://elevenlabs.io/app/api/api-keys"


def validate_elevenlabs_key(api_key: str, timeout: float = 15.0) -> tuple[bool, str]:
    """Validate Speech to Text access without consuming transcription credits."""
    try:
        response = requests.post(
            ELEVENLABS_BATCH_SCRIBE_TOKEN_URL,
            headers={"xi-api-key": api_key.strip()},
            timeout=timeout,
        )
    except requests.Timeout:
        return (
            False,
            "ElevenLabs did not respond in time. Check the connection and try again.",
        )
    except requests.RequestException as exc:
        return False, f"Could not reach ElevenLabs: {exc}"
    if response.status_code == 200:
        return True, ""
    if response.status_code == 401:
        return False, "That ElevenLabs API key was not accepted."
    if response.status_code == 403:
        return (
            False,
            "That key cannot access Speech to Text. Enable Speech to Text access "
            "and check any IP restrictions.",
        )
    return False, f"ElevenLabs returned HTTP {response.status_code}. Try again shortly."


def _existing_openrouter_key() -> str:
    values = dotenv_values(env_path()) if env_path().is_file() else {}
    return str(values.get("OPENROUTER_API_KEY") or "").strip()


def write_setup_files(
    user_name: str,
    elevenlabs_key: str,
    openrouter_key: str = "",
) -> None:
    """Write the first-run secrets and cost-conscious default preferences."""
    cleaned_key = elevenlabs_key.strip()
    if not cleaned_key:
        raise ValueError("An ElevenLabs API key is required for transcription.")
    app_data_dir().mkdir(parents=True, exist_ok=True)
    existing_openrouter = _existing_openrouter_key()
    effective_openrouter = openrouter_key.strip() or existing_openrouter

    existing_values = dotenv_values(env_path()) if env_path().is_file() else {}
    env_values = {
        str(key): str(value)
        for key, value in existing_values.items()
        if key and value is not None
    }
    env_values["ELEVENLABS_API_KEY"] = cleaned_key
    if effective_openrouter:
        env_values["OPENROUTER_API_KEY"] = effective_openrouter
    env_lines = [f"{key}={value}" for key, value in env_values.items()]
    env_temp = env_path().with_suffix(".tmp")
    env_temp.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    os.replace(env_temp, env_path())

    config = {
        "profile": {"user_name": user_name.strip()},
        "meeting_options": {
            "root_folder": None,
            "save_audio": False,
        },
        "model_options": {
            "common": {"language": None},
        },
        "transcription_options": {
            "corrections": {},
        },
        "recording_options": {
            "activation_key": "ctrl+shift+space",
        },
        "misc": {
            "print_to_terminal": False,
            "noise_on_completion": True,
            "snippets_folder": None,
        },
    }
    config_temp = config_path().with_suffix(".tmp")
    config_temp.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(config_temp, config_path())
    setup_marker_path().touch()


class SetupWindow(QDialog):
    """Compact first-run form matching Koe's desktop visual system."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Set up Koe")
        self.setWindowFlags(
            (self.windowFlags() | Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
            & ~Qt.WindowContextHelpButtonHint
        )
        self.setFixedWidth(520)
        self.setModal(True)
        self.setStyleSheet(
            theme.application_stylesheet()
            + f"""
                QLabel#setupMark {{
                    background-color: #0C101D;
                    border: 1px solid {theme.BORDER_COLOR};
                    border-radius: 10px;
                }}
                QLabel#setupFieldLabel {{
                    color: {theme.SECONDARY_TEXT};
                    font-size: 9pt;
                    font-weight: 650;
                }}
                QLineEdit {{
                    min-height: 22px;
                    padding: 8px 11px;
                }}
                QLabel#setupHelpLabel {{
                    color: {theme.DIM_TEXT};
                    font-size: 9pt;
                }}
                QLabel#setupStatusLabel {{
                    color: #A9B6FF;
                    font-size: 9.5pt;
                    font-weight: 600;
                }}
                QLabel#setupStatusLabel[error="true"] {{
                    color: {theme.ERROR_COLOR};
                }}
            """
        )

        icon_path = resource_path("assets", "koe-icon.ico")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        apply_window_icon(self, icon_path, app_id="Koe.Setup.App")

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 26, 32, 24)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(14)
        mark = QLabel()
        mark.setObjectName("setupMark")
        mark.setFixedSize(42, 42)
        mark.setAlignment(Qt.AlignCenter)
        mark_path = resource_path("assets", "koe-icon.png")
        if mark_path.exists():
            screen = QGuiApplication.primaryScreen()
            dpr = max(2.0, float(screen.devicePixelRatio()) if screen else 2.0)
            target_px = int(round(38 * dpr))
            scaled = QPixmap(str(mark_path)).scaled(
                target_px, target_px, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            scaled.setDevicePixelRatio(dpr)
            mark.setPixmap(scaled)
        header.addWidget(mark, 0, Qt.AlignVCenter)
        title = QLabel("Welcome to Koe")
        title.setObjectName("windowTitle")
        header.addWidget(title, 1, Qt.AlignVCenter)
        root.addLayout(header)
        root.addSpacing(20)

        root.addWidget(self._field_label("Your name"))
        root.addSpacing(5)
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Your first name")
        self.name_input.setMinimumHeight(40)
        root.addWidget(self.name_input)

        root.addSpacing(15)
        root.addWidget(self._field_label("ElevenLabs API key"))
        root.addSpacing(5)
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("Paste your ElevenLabs API key")
        self.api_key_input.setMinimumHeight(40)
        root.addWidget(self.api_key_input)

        root.addSpacing(5)
        self.help_label = QLabel(
            f'<a href="{ELEVENLABS_API_KEYS_URL}" style="color: {theme.LINK_COLOR}; text-decoration: none;">'
            "Create or copy an ElevenLabs API key"
            "</a>"
            f'&nbsp;&nbsp;<span style="color: {theme.DIM_TEXT};">·&nbsp;&nbsp;Speech to Text access only</span>'
        )
        self.help_label.setOpenExternalLinks(True)
        self.help_label.setObjectName("setupHelpLabel")
        root.addWidget(self.help_label)

        self.openrouter_input: QLineEdit | None = None
        if not _existing_openrouter_key():
            root.addSpacing(15)
            root.addWidget(self._field_label("OpenRouter API key"))
            root.addSpacing(5)
            self.openrouter_input = QLineEdit()
            self.openrouter_input.setEchoMode(QLineEdit.Password)
            self.openrouter_input.setPlaceholderText(
                "Optional. Adds structured meeting summaries."
            )
            self.openrouter_input.setMinimumHeight(40)
            root.addWidget(self.openrouter_input)

        root.addSpacing(14)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("setupStatusLabel")
        self.status_label.setProperty("error", False)
        self.status_label.hide()
        root.addWidget(self.status_label)

        root.addSpacing(6)
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addStretch()
        self.finish_button = QPushButton("Finish setup")
        self.finish_button.setObjectName("primaryButton")
        self.finish_button.setMinimumSize(130, 38)
        self.finish_button.clicked.connect(self._finish)
        actions.addWidget(self.finish_button)
        root.addLayout(actions)

    @staticmethod
    def _field_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("setupFieldLabel")
        return label

    def _set_status(self, message: str, *, error: bool) -> None:
        self.status_label.setProperty("error", error)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))
        self.adjustSize()

    def _finish(self) -> None:
        name = self.name_input.text().strip()
        elevenlabs_key = self.api_key_input.text().strip()
        if not name:
            self._set_status("Enter the name Koe should use for your voice.", error=True)
            self.name_input.setFocus()
            return
        if not elevenlabs_key:
            self._set_status(
                "An ElevenLabs API key is required for transcription.", error=True
            )
            self.api_key_input.setFocus()
            return

        self.finish_button.setEnabled(False)
        self._set_status("Checking ElevenLabs speech-to-text…", error=False)
        QApplication.processEvents()
        valid, message = validate_elevenlabs_key(elevenlabs_key)
        if not valid:
            self._set_status(message, error=True)
            self.finish_button.setEnabled(True)
            return

        try:
            openrouter_key = (
                self.openrouter_input.text() if self.openrouter_input else ""
            )
            write_setup_files(name, elevenlabs_key, openrouter_key)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could not save setup", str(exc))
            self.finish_button.setEnabled(True)
            return
        self.accept()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        enable_dark_titlebar(self)


def run_setup_dialog() -> bool:
    window = SetupWindow()
    return window.exec_() == QDialog.Accepted
