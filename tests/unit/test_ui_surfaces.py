import os
import sys
import wave
from array import array
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QPoint, QRect, QSize, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def reset_config_manager():
    from utils import ConfigManager

    original = ConfigManager._instance
    ConfigManager._instance = None
    yield
    ConfigManager._instance = original


def test_settings_autosaves_without_footer_or_retired_controls(qapp):
    from ui.settings_window import SettingsWindow, ToggleRow

    window = SettingsWindow()
    labels = " ".join(label.text() for label in window.findChildren(QLabel)).lower()
    button_texts = [button.text() for button in window.findChildren(QPushButton)]

    assert window.findChild(QFrame, "settingsFooter") is None
    assert "Cancel" not in button_texts
    assert "Save changes" not in button_texts
    assert window.save_status_label.text() == ""
    assert window.save_status_label.isHidden()
    assert "elevenlabs" not in labels
    assert "keep koe focused" not in labels
    assert "profile" not in labels
    # Sections carry titles only; explanatory prose was deliberately removed.
    assert not any("choose where" in label for label in labels)
    assert "no-verbatim mode is always on" not in labels
    assert "koe uses one speech-to-text path" not in labels
    assert hasattr(window, "save_meeting_audio_checkbox")
    assert window.save_meeting_audio_checkbox.text() == "Save Scribe meeting audio"
    assert isinstance(window.save_meeting_audio_checkbox, ToggleRow)
    assert not hasattr(window, "save_markdown_checkbox")
    # Scribe and Transcripts share one summary toggle wording.
    assert [t.text() for t in window.findChildren(ToggleRow)].count(
        "Generate a summary based on the transcript"
    ) == 2
    assert window.findChildren(QCheckBox) == []
    assert "microphone.wav and meeting-audio.wav" not in labels
    window.show()
    qapp.processEvents()
    original_size = window.size()
    window.resize(window.width(), 980)
    qapp.processEvents()
    assert window.size() == original_size
    assert window.minimumSize() == window.maximumSize() == window.size()
    assert not window.windowFlags() & Qt.WindowMaximizeButtonHint
    assert window.windowFlags() & Qt.MSWindowsFixedSizeDialogHint
    assert window.findChildren(QFrame, "card") == []
    sections = window.findChildren(QFrame, "settingsSection")
    sections_by_title = {
        next(
            label.text()
            for label in section.findChildren(QLabel)
            if label.objectName() == "sectionTitle"
        ): section
        for section in sections
    }
    section_headings = {
        title: next(
            label
            for label in section.findChildren(QLabel)
            if label.objectName() == "sectionTitle" and label.text() == title
        )
        for title, section in sections_by_title.items()
    }
    assert (
        len(
            {
                heading.mapTo(sections_by_title[title], QPoint()).y()
                for title, heading in section_headings.items()
            }
        )
        == 1
    )
    profile = sections_by_title["Your name"]
    storage = sections_by_title["Storage"]
    scribe_section = sections_by_title["Scribe"]
    assert "Transcription" not in sections_by_title
    assert "Recording" not in sections_by_title
    assert window.user_name_input.parentWidget() is profile
    assert window.save_meeting_audio_checkbox.parentWidget() is scribe_section
    assert window.save_meeting_audio_checkbox.parentWidget() is not storage
    assert "show the snippet status card" not in labels
    assert all(
        section.sizePolicy().verticalPolicy() == QSizePolicy.Maximum
        for section in sections_by_title.values()
    )
    assert all(
        section.layout().alignment() & Qt.AlignTop
        for section in sections_by_title.values()
    )
    # Profile, Storage, Scribe, Transcripts and Snippet are separated by dividers.
    assert len(window.findChildren(QFrame, "settingsDivider")) == 4
    assert "changes save automatically" in labels
    assert (
        label.text() for label in storage.findChildren(QLabel)
    )
    storage_titles = [label.text() for label in storage.findChildren(QLabel)]
    assert "Storage" in storage_titles
    assert "Snippets folder" in storage_titles
    assert not any(text.startswith("Choose where") for text in storage_titles)
    assert not any(
        text.startswith("Transcript PDF and Markdown files are always saved")
        for text in (label.text() for label in scribe_section.findChildren(QLabel))
    )
    assert (
        window.snippets_input.mapTo(window, QPoint()).y()
        < window.meetings_input.mapTo(window, QPoint()).y()
        < window.transcripts_input.mapTo(window, QPoint()).y()
    )

    # Placeholders show the real resolved folders, not a hardcoded guess: a
    # source run keeps snippets beside the checkout.
    from paths import (
        default_meetings_dir,
        default_snippets_dir,
        default_transcripts_dir,
    )

    assert window.snippets_input.placeholderText() == (
        f"Default: {default_snippets_dir()}"
    )
    assert window.meetings_input.placeholderText() == (
        f"Default: {default_meetings_dir()}"
    )
    assert window.transcripts_input.placeholderText() == (
        f"Default: {default_transcripts_dir()}"
    )
    assert "esc to close" not in labels
    assert not hasattr(window, "provider_combo")

    window.close()


def test_escape_closes_settings_without_emitting_save(qapp):
    from ui.settings_window import SettingsWindow

    window = SettingsWindow()
    saved = []
    window.settings_saved.connect(lambda: saved.append(True))
    window.show()
    qapp.processEvents()

    QTest.keyClick(window, Qt.Key_Escape)
    qapp.processEvents()

    assert not window.isVisible()
    assert saved == []


def test_settings_debounces_changes_and_saves_automatically(qapp, monkeypatch):
    from ui.settings_window import SettingsWindow
    from utils import ConfigManager

    writes = []
    monkeypatch.setattr(ConfigManager, "save_config", lambda: writes.append(True))
    window = SettingsWindow()
    closed_after_change = []
    window.settings_saved.connect(lambda: closed_after_change.append(True))
    window.show()
    qapp.processEvents()

    window.user_name_input.setText("Alex Autosave")
    assert window.save_status_label.text() == "Saving…"
    assert window.save_status_label.isVisible()
    QTest.qWait(420)

    assert writes == [True]
    assert ConfigManager.get_config_value("profile", "user_name") == "Alex Autosave"
    assert window.save_status_label.text() == "Saved"
    window.close()
    assert closed_after_change == [True]


def test_status_and_scribe_construct_with_new_copy(qapp, monkeypatch, tmp_path):
    from meeting.app import (
        MODE_IN_PERSON_GROUP,
        MODE_IN_PERSON_ONE_ON_ONE,
        MODE_ONLINE_GROUP,
        MODE_ONLINE_ONE_ON_ONE,
        MeetingTypeDialog,
        ScribeWindow,
    )
    from ui.status_window import StatusWindow
    from utils import ConfigManager

    status = StatusWindow()
    status.updateStatus("recording")
    listening_width = status.width()
    listening_positions = [
        widget.mapTo(status, QPoint()).x()
        for widget in (
            status.indicator,
            status.status_label,
            status.timer_label,
            status.cancel_button,
        )
    ]
    assert status.status_label.text() == "Listening"
    assert status.cancel_button.isVisible()
    assert status.cancel_button.accessibleName() == "Cancel snippet"
    cancelled = []
    status.cancelSignal.connect(lambda: cancelled.append(True))
    QTest.mouseClick(status.cancel_button, Qt.LeftButton)
    assert cancelled == [True]
    assert not hasattr(status, "helper_label")
    assert status.width() == 207
    assert status.height() <= 54
    assert status.status_label.width() == 88
    assert (
        status.timer_label.mapTo(status, QPoint()).x()
        - (
            status.status_label.mapTo(status, QPoint()).x()
            + status.status_label.width()
        )
        == 7
    )
    assert "border: none" in status.timer_label.styleSheet().lower()
    assert "font-size: 9pt" in status.timer_label.styleSheet().lower()
    status.updateStatus("transcribing")
    assert status.status_label.text() == "Transcribing"
    assert status.cancel_button.isVisible()
    assert status.cancel_button.accessibleName() == "Dismiss transcription"
    assert status.width() == listening_width
    assert [
        widget.mapTo(status, QPoint()).x()
        for widget in (
            status.indicator,
            status.status_label,
            status.timer_label,
            status.cancel_button,
        )
    ] == listening_positions
    assert "elevenlabs" not in status.status_label.text().lower()
    dismissed = []
    status.dismissSignal.connect(lambda: dismissed.append(True))
    QTest.mouseClick(status.cancel_button, Qt.LeftButton)
    assert dismissed == [True]
    assert not status.isVisible()
    assert "#dda1a7" in status.cancel_button.styleSheet().lower()

    chooser = MeetingTypeDialog()
    chooser.show()
    qapp.processEvents()
    assert chooser.selected_mode is None
    assert chooser.minimumSize() == chooser.maximumSize() == QSize(500, 180)
    assert chooser.pages.currentWidget() is chooser.location_page
    assert [button.text() for button in chooser.location_buttons.values()] == [
        "Online",
        "In person",
    ]
    assert [button.text() for button in chooser.participant_buttons.values()] == [
        "2 participants",
        "3+ participants",
    ]
    chooser_copy = " ".join(label.text() for label in chooser.findChildren(QLabel))
    assert "Choose every time" not in chooser_copy
    assert "microphone" not in chooser_copy
    assert all(
        not button.autoDefault()
        for button in (
            *chooser.location_buttons.values(),
            *chooser.participant_buttons.values(),
            chooser.back_button,
        )
    )
    QTest.mouseClick(chooser.location_buttons["online"], Qt.LeftButton)
    assert chooser.pages.currentWidget() is chooser.participant_page
    assert chooser.selected_mode is None
    qapp.processEvents()
    assert chooser.back_button.text() == "← Back"
    assert chooser.back_button.mapTo(chooser, QPoint()).y() < (
        chooser.participant_heading.mapTo(chooser, QPoint()).y()
    )
    assert chooser.location_heading.mapTo(chooser, QPoint()).y() == (
        chooser.participant_heading.mapTo(chooser, QPoint()).y()
    )
    participant_buttons_bottom = max(
        button.mapTo(chooser, QPoint()).y() + button.height()
        for button in chooser.participant_buttons.values()
    )
    bottom_breathing_room = chooser.height() - participant_buttons_bottom
    assert 30 <= bottom_breathing_room <= 45
    QTest.mouseClick(chooser.back_button, Qt.LeftButton)
    assert chooser.pages.currentWidget() is chooser.location_page
    QTest.mouseClick(chooser.location_buttons["online"], Qt.LeftButton)
    QTest.mouseClick(chooser.participant_buttons["two"], Qt.LeftButton)
    assert chooser.selected_mode == MODE_ONLINE_ONE_ON_ONE
    assert chooser.result() == QDialog.Accepted

    scribe = ScribeWindow(MODE_ONLINE_ONE_ON_ONE)
    scribe.show()
    qapp.processEvents()
    original_size = scribe.size()
    scribe.resize(1100, 800)
    qapp.processEvents()
    assert scribe.size() == original_size == QSize(760, 590)
    assert scribe.minimumSize() == scribe.maximumSize() == scribe.size()
    assert not scribe.windowFlags() & Qt.WindowMaximizeButtonHint
    assert scribe.windowFlags() & Qt.MSWindowsFixedSizeDialogHint
    labels = " ".join(label.text() for label in scribe.findChildren(QLabel))
    assert scribe.record_button.text() == "Start"
    assert scribe.record_button.objectName() == "startButton"
    assert scribe.record_button.size().width() == 72
    assert scribe.meeting_name_input.placeholderText().startswith(
        "e.g. Invoice workflow"
    )
    assert scribe.meeting_field_label.text() == "Meeting name"
    assert scribe.participant_field_label.text() == "Participant name"
    assert scribe.participant_input.placeholderText() == "Full name works best"
    assert scribe.participant_input.isVisible()
    assert scribe.meeting_mode_summary.accessibleName() == "Meeting type"
    assert scribe.meeting_mode_summary.text() == "Online • 2 participants"
    assert not hasattr(scribe, "meeting_type_value")
    assert not hasattr(scribe, "change_meeting_type_button")
    assert scribe.meeting_name_field.width() == scribe.participant_field.width()
    assert scribe.meeting_name_field.mapTo(scribe, QPoint()).x() == (
        scribe.notes_edit.mapTo(scribe, QPoint()).x()
    )
    assert (
        scribe.participant_field.mapTo(scribe, QPoint()).x()
        + scribe.participant_field.width()
        == scribe.notes_edit.mapTo(scribe, QPoint()).x() + scribe.notes_edit.width()
    )
    action_y = scribe.action_stack.mapTo(scribe, QPoint()).y()
    timer_y = scribe.timer_label.mapTo(scribe, QPoint()).y()
    divider_y = scribe.divider.mapTo(scribe, QPoint()).y()
    assert action_y + scribe.action_stack.height() // 2 == (
        timer_y + scribe.timer_label.height() // 2
    )
    assert scribe.meeting_mode == MODE_ONLINE_ONE_ON_ONE
    assert "Meeting notes" in labels
    assert "Scribe" in labels
    assert "Capture the conversation" not in labels
    assert "Saved with the meeting" not in labels
    assert scribe.timer_label.objectName() == "scribeTimer"
    assert scribe.record_button.mapTo(scribe, QPoint()).x() < (
        scribe.timer_label.mapTo(scribe, QPoint()).x()
    )
    assert scribe.participant_input.maximumWidth() > 360
    assert "border: 1px" in scribe.styleSheet().lower()
    assert "background: transparent" in scribe.styleSheet().lower()
    assert "qlabel#scribemodesummary" in scribe.styleSheet().lower()
    assert "border: none" in scribe.styleSheet().lower()

    scribe._set_record_button_state(recording=True)
    assert scribe.record_button.text() == "Stop"
    assert scribe.record_button.objectName() == "stopButton"
    assert not scribe.record_button.icon().isNull()
    assert not hasattr(scribe, "recording_indicator")
    assert scribe.record_button.size().width() == 72
    assert scribe.record_button.iconSize() == QSize(14, 10)
    scribe._set_record_button_state(recording=False)

    captured_flags = []
    monkeypatch.setattr(
        QInputDialog,
        "exec_",
        lambda dialog: captured_flags.append(dialog.windowFlags()) or QDialog.Rejected,
    )
    scribe._prompt_for_meeting_name()
    scribe._prompt_for_participant_name()
    assert len(captured_flags) == 2
    assert all(not flags & Qt.WindowContextHelpButtonHint for flags in captured_flags)

    scribe.timer_label.setText("12:34")
    scribe._show_processing()
    qapp.processEvents()
    assert scribe.working_status_label.text() == "Preparing"
    assert scribe.action_stack.currentWidget() is scribe.status_controls_widget
    assert scribe.timer_label.text() == "12:34"
    assert scribe.timer_label.isVisible()
    assert scribe.header_state_row.isVisible()
    assert not scribe.header_state_label.isVisible()
    assert scribe.divider.mapTo(scribe, QPoint()).y() == divider_y
    scribe._on_worker_status("Transcribing your audio...")
    assert scribe.working_status_label.text() == "Transcribing"
    scribe._on_worker_status("Transcribing other audio...")
    assert scribe.working_status_label.text() == "Transcribing"
    scribe._on_worker_status("Generating summary...")
    assert scribe.working_status_label.text() == "Summarising"
    assert (
        scribe._concise_error('Failed: ElevenLabs HTTP 400: {"detail":"invalid audio"}')
        == "Couldn’t process audio"
    )
    scribe._on_worker_error("No speech detected in either stream.")
    qapp.processEvents()
    assert scribe.action_stack.currentWidget() is scribe.record_controls_widget
    assert scribe.header_state_label.text() == "No speech detected"
    assert scribe.header_state_label.toolTip() == "No speech detected in either stream."
    assert scribe.header_state_row.isVisible()
    assert scribe.header_state_label.isVisible()
    no_speech_text_left = (
        scribe.header_state_label.mapTo(scribe, QPoint()).x()
        + scribe.header_state_label.contentsMargins().left()
    )
    assert no_speech_text_left == scribe.record_button.mapTo(scribe, QPoint()).x()
    assert scribe.record_button.text() == "Start"
    assert scribe.timer_label.text() == "00:00"
    assert scribe.meeting_name_input.isEnabled()
    assert scribe.participant_input.isEnabled()
    assert scribe.notes_edit.isEnabled()
    message_top = scribe.header_state_label.mapTo(scribe, QPoint()).y()
    message_bottom = message_top + scribe.header_state_label.height()
    timer_bottom = scribe.timer_label.mapTo(scribe, QPoint()).y() + scribe.timer_label.height()
    divider_top = scribe.divider.mapTo(scribe, QPoint()).y()
    assert divider_top == divider_y
    assert message_top - timer_bottom > divider_top - message_bottom
    assert divider_top - message_bottom <= 2
    assert not hasattr(scribe, "status_label")

    scribe.output_root = Path("C:/tmp/Meetings")
    scribe.meeting_started_at = datetime(2026, 7, 14, 9, 30)
    first_meeting_dir = scribe._meeting_directory_for_session("Management Meeting")
    scribe.recording_started_at = datetime(2026, 7, 14, 9, 45)
    second_meeting_dir = scribe._meeting_directory_for_session("Renamed Meeting")
    assert second_meeting_dir == first_meeting_dir

    scribe._on_worker_error("Provider request failed")
    qapp.processEvents()
    assert scribe.action_stack.currentWidget() is scribe.recovery_controls_widget
    assert scribe.recovery_button.text() == "Recovery Folder"
    assert scribe.recovery_button.height() == 34
    assert scribe.header_state_label.text() == "Couldn’t process audio"
    assert scribe.timer_label.isVisible()
    assert scribe.divider.mapTo(scribe, QPoint()).y() == divider_y
    processing_error_text_left = (
        scribe.header_state_label.mapTo(scribe, QPoint()).x()
        + scribe.header_state_label.contentsMargins().left()
    )
    assert processing_error_text_left == scribe.recovery_button.mapTo(
        scribe, QPoint()
    ).x()

    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    summary_pdf = meeting_dir / "summary.pdf"
    transcript_pdf = meeting_dir / "transcript.pdf"
    summary_pdf.write_bytes(b"summary")
    transcript_pdf.write_bytes(b"transcript")
    scribe._on_worker_done(str(meeting_dir), str(summary_pdf))
    qapp.processEvents()
    assert not scribe.action_stack.isVisible()
    assert not scribe.timer_label.isVisible()
    assert scribe.header_state_row.isVisible()
    assert not scribe.header_state_label.isVisible()
    assert scribe.divider.mapTo(scribe, QPoint()).y() == divider_y
    assert scribe.completion_options.isVisible()
    assert scribe.open_summary_button.text() == "Summary"
    assert scribe.open_transcript_button.text() == "Transcript"
    assert scribe.open_summary_button.accessibleName() == "Open summary"
    assert scribe.open_transcript_button.accessibleName() == "Open transcript"
    assert scribe.open_summary_button.objectName() == "summaryButton"
    assert scribe.open_transcript_button.objectName() == "transcriptButton"
    assert scribe.open_summary_button.height() == 30
    assert scribe.open_transcript_button.height() == 30
    assert scribe.completion_options.objectName() == "completionOptions"
    assert scribe.folder_button.text() == "Open folder"
    assert scribe.folder_button.objectName() == "folderButton"
    assert scribe.folder_button.accessibleName() == "Open meeting folder"
    assert scribe.folder_button.height() == 24
    assert scribe.folder_button.isVisible()
    assert not hasattr(scribe, "completion_buttons")
    assert scribe.completion_options.height() == 30
    assert scribe.completion_options.width() == scribe.folder_button.width()
    button_gap = scribe.open_transcript_button.mapTo(
        scribe.completion_options, QPoint()
    ).x() - (
        scribe.open_summary_button.mapTo(scribe.completion_options, QPoint()).x()
        + scribe.open_summary_button.width()
    )
    assert button_gap == 7
    completion_right = (
        scribe.completion_options.mapTo(scribe.centralWidget(), QPoint()).x()
        + scribe.completion_options.width()
    )
    assert scribe.centralWidget().width() - completion_right == 28
    assert scribe.open_transcript_button.mapTo(scribe.centralWidget(), QPoint()).x() + (
        scribe.open_transcript_button.width()
    ) == completion_right
    assert scribe.folder_button.mapTo(scribe.centralWidget(), QPoint()).x() == (
        scribe.open_summary_button.mapTo(scribe.centralWidget(), QPoint()).x()
    )
    assert (
        scribe.folder_button.mapTo(scribe, QPoint()).y()
        == scribe.open_summary_button.mapTo(scribe, QPoint()).y()
        + scribe.open_summary_button.height()
        + 4
    )
    assert scribe.divider.mapTo(scribe, QPoint()).y() - (
        scribe.folder_button.mapTo(scribe, QPoint()).y() + scribe.folder_button.height()
    ) == 4
    assert scribe.open_summary_button.width() >= (
        scribe.open_summary_button.fontMetrics().horizontalAdvance("Summary") + 24
    )
    assert scribe.open_transcript_button.width() >= (
        scribe.open_transcript_button.fontMetrics().horizontalAdvance("Transcript")
        + 24
    )
    assert scribe.open_summary_button.width() < 120
    assert scribe.open_transcript_button.width() < 180
    assert scribe.folder_button.width() >= (
        scribe.folder_button.fontMetrics().horizontalAdvance("Open folder") + 24
    )
    assert scribe._done_summary_path == str(summary_pdf)
    assert scribe._done_transcript_path == str(transcript_pdf)

    from PyQt5.QtGui import QDesktopServices

    opened_paths = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_paths.append(url.toLocalFile()) or True),
    )
    QTest.mouseClick(scribe.open_summary_button, Qt.LeftButton)
    QTest.mouseClick(scribe.open_transcript_button, Qt.LeftButton)
    QTest.mouseClick(scribe.folder_button, Qt.LeftButton)
    assert [Path(path) for path in opened_paths] == [
        summary_pdf,
        transcript_pdf,
        meeting_dir,
    ]

    from meeting.app import SUMMARY_FAILED, SUMMARY_NOT_CONFIGURED

    scribe._on_worker_done(str(meeting_dir), "", SUMMARY_NOT_CONFIGURED)
    qapp.processEvents()
    assert scribe._done_summary_path == ""
    assert scribe.open_summary_button.isHidden()
    assert scribe.open_transcript_button.isVisible()
    assert scribe.open_transcript_button.property("primaryCompletion") is True
    assert not scribe.header_state_label.isVisible()
    assert scribe.folder_button.isVisible()
    assert scribe.completion_options.width() == scribe.open_transcript_button.width()
    assert scribe.folder_button.width() == scribe.open_transcript_button.width()
    assert scribe.folder_button.mapTo(scribe.centralWidget(), QPoint()).x() == (
        scribe.open_transcript_button.mapTo(scribe.centralWidget(), QPoint()).x()
    )

    scribe._on_worker_done(str(meeting_dir), "", SUMMARY_FAILED)
    qapp.processEvents()
    assert scribe.open_summary_button.isHidden()
    assert scribe.header_state_label.text() == "Summary unavailable"
    assert scribe.header_state_label.isVisible()
    assert scribe.header_state_label.alignment() & Qt.AlignRight
    assert "saved successfully" in scribe.header_state_label.toolTip()
    assert scribe.folder_button.isVisible()
    assert scribe.header_state_label.mapTo(scribe, QPoint()).x() + (
        scribe.header_state_label.width()
    ) <= scribe.folder_button.mapTo(scribe, QPoint()).x()
    QTest.mouseClick(scribe.folder_button, Qt.LeftButton)
    assert Path(opened_paths[-1]) == meeting_dir

    transcript_pdf.unlink()
    transcript_markdown = meeting_dir / "transcript.md"
    transcript_markdown.write_text("transcript", encoding="utf-8")
    assert (
        scribe._preferred_document_path(str(meeting_dir), "transcript")
        == str(transcript_markdown)
    )
    assert not hasattr(scribe, "close_button")

    class FakeCapture:
        def __init__(self, _temp_dir):
            pass

        @staticmethod
        def start():
            return True

    monkeypatch.setattr("meeting.app.AudioCapture", FakeCapture)
    scribe._start_recording()
    assert scribe.meeting_mode_summary.text() == "Online • 2 participants"
    scribe.elapsed_timer.stop()
    scribe.recording_pulse_timer.stop()
    scribe.capture = None
    scribe.close()

    group_scribe = ScribeWindow(MODE_ONLINE_GROUP)
    assert group_scribe.meeting_field_label.text() == "Meeting name"
    assert group_scribe.meeting_name_input.placeholderText().startswith(
        "e.g. Invoice workflow"
    )
    assert group_scribe.meeting_mode_summary.text() == "Online • 3+ participants"
    assert not group_scribe.participant_input.isVisible()
    group_scribe.close()

    in_person_scribe = ScribeWindow(MODE_IN_PERSON_GROUP)
    assert in_person_scribe.meeting_field_label.text() == "Meeting name"
    assert in_person_scribe.meeting_name_input.placeholderText().startswith(
        "e.g. Invoice workflow"
    )
    assert in_person_scribe.meeting_mode_summary.text() == "In person • 3+ participants"
    assert not in_person_scribe.participant_input.isVisible()
    in_person_scribe.close()

    in_person_one_on_one = ScribeWindow(MODE_IN_PERSON_ONE_ON_ONE)
    in_person_one_on_one.show()
    qapp.processEvents()
    assert in_person_one_on_one.meeting_mode_summary.text() == (
        "In person • 2 participants"
    )
    assert in_person_one_on_one.participant_input.isVisible()
    in_person_one_on_one.close()


@pytest.mark.parametrize(
    ("location", "participants", "expected_mode"),
    [
        ("online", "two", "online_one_on_one"),
        ("online", "group", "online_group"),
        ("in_person", "two", "in_person_one_on_one"),
        ("in_person", "group", "in_person_group"),
    ],
)
def test_two_step_meeting_chooser_maps_all_four_modes(
    qapp, location, participants, expected_mode
):
    from meeting.app import MeetingTypeDialog

    chooser = MeetingTypeDialog()
    chooser.show()
    qapp.processEvents()
    QTest.mouseClick(chooser.location_buttons[location], Qt.LeftButton)
    QTest.mouseClick(chooser.participant_buttons[participants], Qt.LeftButton)

    assert chooser.result() == QDialog.Accepted
    assert chooser.selected_mode == expected_mode


def test_initialization_card_is_compact_and_uses_the_koe_icon(qapp):
    from ui.initialization_window import InitializationWindow

    window = InitializationWindow()
    labels = " ".join(
        label.text() for label in window.findChildren(QLabel) if label.text()
    )

    assert window.size() == QSize(184, 64)
    assert labels == "Koe Initializing…"
    assert "Getting things ready" not in labels
    assert window.icon_label.pixmap() is not None
    assert not window.icon_label.pixmap().isNull()
    window._do_close()


def test_tray_menu_uses_shared_non_terminal_theme(qapp):
    from ui import theme

    menu = QMenu()
    menu.setStyleSheet(theme.tray_menu_stylesheet())
    menu.addAction("Start Scribe")
    menu.addAction("Settings")

    stylesheet = menu.styleSheet().lower()
    assert "segoe ui" in stylesheet
    assert theme.ACCENT_SOFT.lower() in stylesheet
    assert theme.BORDER_COLOR.lower() in stylesheet


def test_tray_menu_position_opens_above_taskbar_and_stays_on_screen():
    from main import tray_menu_position

    available = QRect(0, 0, 1920, 1032)
    cursor = QPoint(1810, 1060)
    menu_size = QSize(168, 156)
    position = tray_menu_position(cursor, menu_size, available)

    assert position.y() + menu_size.height() - 1 <= available.bottom()
    assert position.y() < cursor.y()
    assert available.left() <= position.x()
    assert position.x() + menu_size.width() - 1 <= available.right()


def test_applying_settings_never_stops_an_active_snippet(monkeypatch):
    import main

    class Listener:
        reloads = 0

        def load_activation_keys(self):
            self.reloads += 1

    class ActiveThread:
        stop_calls = 0

        def stop(self):
            self.stop_calls += 1

    class FakeApp:
        _components_initialized = True
        key_listener = Listener()
        result_thread = ActiveThread()

    fake = FakeApp()
    monkeypatch.setattr(main, "_debug", lambda _message: None)
    main.KoeApp.apply_settings(fake)

    assert fake.key_listener.reloads == 1
    assert fake.result_thread.stop_calls == 0
    assert not hasattr(main.KoeApp, "restart_app")
    assert not hasattr(main.KoeApp, "stop_result_thread")


def test_only_tray_exit_is_wired_to_process_shutdown():
    import inspect

    import main

    initialize_source = inspect.getsource(main.KoeApp.initialize_components)
    tray_source = inspect.getsource(main.KoeApp.create_tray_icon)

    assert "closeApp.connect(self.exit_app)" not in initialize_source
    assert 'QAction("Quit Koe"' in tray_source
    assert "exit_action.triggered.connect(self.exit_app)" in tray_source


@pytest.fixture
def snippet_card(qapp, monkeypatch):
    from ui import status_window

    monkeypatch.setattr(status_window, "_debug", lambda _message: None)
    status = status_window.StatusWindow()
    yield status
    status.timer.stop()
    status.pulse_timer.stop()
    status.close()


@pytest.mark.parametrize("retry_after", [2.0, 15.0])
def test_retrying_preserves_snippet_geometry_duration_and_pulse(
    qapp, monkeypatch, snippet_card, retry_after
):
    from ui import status_window, theme

    clock = [100.0]
    monkeypatch.setattr(status_window.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(status_window.time, "time", lambda: clock[0])
    status = snippet_card

    def geometry():
        return (
            status.geometry(),
            tuple(
                QRect(widget.mapTo(status, QPoint()), widget.size())
                for widget in (
                    status.indicator,
                    status.status_label,
                    status.timer_label,
                    status.cancel_button,
                )
            ),
        )

    status.updateStatus("recording")
    qapp.processEvents()
    original_geometry = geometry()
    assert status.size() == status.minimumSize() == status.maximumSize() == QSize(207, 52)
    clock[0] = 138.0
    status.update_timer()
    assert status.timer_label.text() == "00:38"
    status.updateStatus("transcribing")
    qapp.processEvents()
    assert status.status_label.text() == "Transcribing"
    assert geometry() == original_geometry
    dismiss_style = status.cancel_button.styleSheet()
    dismiss_tooltip = status.cancel_button.toolTip()

    clock[0] += retry_after
    status.update_timer()
    assert status.status_label.text() == ("Waiting" if retry_after >= 15 else "Transcribing")
    assert geometry() == original_geometry
    assert status.timer_label.text() == "00:38"
    transcription_start = status.transcription_start_time
    status.statusSignal.emit("retrying")
    qapp.processEvents()
    assert status.current_status == "retrying"
    assert status.status_label.text() == "Retrying"
    assert status.status_label.toolTip() == ""
    assert status.timer_label.toolTip() == "Recording duration"
    assert status.recording_start_time is None
    assert status.transcription_start_time == transcription_start
    assert status.cancel_button.isVisible() and status.cancel_button.isEnabled()
    assert status.cancel_button.accessibleName() == "Dismiss transcription"
    assert status.cancel_button.styleSheet() == dismiss_style
    assert status.cancel_button.toolTip() == dismiss_tooltip
    assert status._indicator_color == theme.ACCENT_COLOR
    assert status.timer.isActive() and status.timer.interval() == 1000
    assert status.pulse_timer.isActive() and status.pulse_timer.interval() == 700
    assert geometry() == original_geometry

    status._pulse_on = True
    status._pulse_indicator()
    assert status.indicator._color.name() == theme.DIM_TEXT.lower()
    status._pulse_indicator()
    assert status.indicator._color.name() == theme.ACCENT_COLOR.lower()
    for update in ("retrying", "transcribing"):
        clock[0] += 60
        status.statusSignal.emit(update)
        status.update_timer()
        qapp.processEvents()
        assert status.current_status == "retrying"
        assert status.status_label.text() == "Retrying"
        assert status.timer_label.text() == "00:38"
        assert status.transcription_start_time == transcription_start
        assert geometry() == original_geometry


@pytest.mark.parametrize("dismiss_from", ["transcribing", "waiting", "retrying"])
def test_processing_dismissal_stays_hidden_on_retry_updates(
    monkeypatch, snippet_card, dismiss_from
):
    from ui import status_window

    clock = [100.0]
    monkeypatch.setattr(status_window.time, "monotonic", lambda: clock[0])
    status = snippet_card
    signals = []
    status.cancelSignal.connect(lambda: signals.append("cancel"))
    status.dismissSignal.connect(lambda: signals.append("dismiss"))
    status.closeSignal.connect(lambda: signals.append("close"))
    status.updateStatus("recording")
    status.timer_label.setText("00:38")
    status.updateStatus("transcribing")
    if dismiss_from == "waiting":
        clock[0] += 15
        status.update_timer()
        assert status.status_label.text() == "Waiting"
    elif dismiss_from == "retrying":
        status.statusSignal.emit("retrying")

    QTest.mouseClick(status.cancel_button, Qt.LeftButton)
    assert signals == ["dismiss"]
    assert status.current_status == "dismissed"
    assert not status.isVisible()
    assert not status.cancel_button.isEnabled()
    assert not status.timer.isActive()
    assert not status.pulse_timer.isActive()
    assert status.transcription_start_time is None
    for update in ("retrying", "retrying", "transcribing", "complete", "error"):
        status.statusSignal.emit(update)
        status.update_timer()
        status._handle_close()
        assert status.current_status == "dismissed"
        assert not status.isVisible()
        assert not status.timer.isActive()
        assert not status.pulse_timer.isActive()
        assert status.transcription_start_time is None
        assert status.timer_label.text() == "00:38"
        assert signals == ["dismiss"]


@pytest.mark.parametrize("outcome", ["complete", "error", "showError"])
def test_retrying_terminal_states_stop_timers(monkeypatch, snippet_card, outcome):
    from ui import status_window, theme

    scheduled = []
    monkeypatch.setattr(
        status_window.QTimer, "singleShot", lambda delay, callback: scheduled.append((delay, callback))
    )
    status = snippet_card
    status.updateStatus("recording")
    status.timer_label.setText("00:38")
    status.updateStatus("transcribing")
    status.statusSignal.emit("retrying")
    if outcome == "showError":
        status.showError("Request failed")
    else:
        status.updateStatus(outcome)
    assert not status.timer.isActive()
    assert not status.pulse_timer.isActive()
    assert status.recording_start_time is None
    assert status.transcription_start_time is None
    assert not status.cancel_button.isVisible()
    assert status.timer_label.text() == ("—" if outcome == "showError" else "00:38")
    if outcome == "complete":
        assert status.current_status == "complete"
        assert not status.isVisible()
        assert scheduled == []
    else:
        assert status.current_status == "error"
        assert status.status_label.text() == "Failed"
        assert status._indicator_color == theme.ERROR_COLOR
        assert status.isVisible()
        assert len(scheduled) == 1
        assert scheduled[0][0] == 3500
        scheduled[0][1]()
        assert not status.isVisible()


@pytest.mark.parametrize("outcome", ["complete", "error", "dismiss"])
def test_slow_transcription_keeps_recording_duration_and_stops_timers(qapp, monkeypatch, outcome):
    from ui import status_window

    clock = [100.0]
    monkeypatch.setattr(status_window.time, "monotonic", lambda: clock[0])
    status = status_window.StatusWindow()
    try:
        status.updateStatus("recording")
        original_size = status.size()
        status.timer_label.setText("00:38")
        status.updateStatus("transcribing")
        assert status.timer.isActive()
        assert status.timer_label.text() == "00:38"
        assert status.timer_label.toolTip() == "Recording duration"
        transcribing_text_width = status.status_label.fontMetrics().horizontalAdvance(
            status.status_label.text()
        )
        clock[0] = 114.0
        status.update_timer()
        assert status.timer_label.text() == "00:38"
        assert status.status_label.text() == "Transcribing"
        clock[0] = 115.0
        status.update_timer()
        assert status.timer_label.text() == "00:38"
        assert status.status_label.text() == "Waiting"
        clock[0] = 163.6
        status.update_timer()
        assert status.timer_label.text() == "00:38"
        assert status.size() == original_size
        assert status.status_label.fontMetrics().horizontalAdvance(
            status.status_label.text()
        ) <= transcribing_text_width
        assert "Snippets" in status.cancel_button.toolTip()
        assert status.cancel_button.isEnabled()

        dismissed = []
        status.dismissSignal.connect(lambda: dismissed.append(True))
        if outcome == "dismiss":
            status._handle_close()
            assert dismissed == [True]
        elif outcome == "error":
            status.showError("Request failed")
        else:
            status.updateStatus("complete")
        assert not status.timer.isActive()
        assert not status.pulse_timer.isActive()
        assert status.transcription_start_time is None

        status.updateStatus("recording")
        assert status.status_label.text() == "Listening"
        assert status.status_label.toolTip() == ""
        assert status.timer_label.text() == "00:00"
    finally:
        status.timer.stop()
        status.pulse_timer.stop()
        status.close()


def test_dismissed_transcription_never_reaches_clipboard_or_beep(monkeypatch):
    import main
    from utils import ConfigManager

    class Listener:
        starts = 0

        def start(self):
            self.starts += 1

    class StatusWindow:
        @staticmethod
        def isVisible():
            return False

    class FakeApp:
        recording_start_time = 1.0
        processing_result = False
        suppress_current_result = True
        key_listener = Listener()
        status_window = StatusWindow()
        copied = []

        def _copy_to_clipboard(self, value):
            self.copied.append(value)
            return True

    def fake_config(*keys):
        values = {
            ("misc", "noise_on_completion"): False,
        }
        return values.get(tuple(keys))

    fake = FakeApp()
    monkeypatch.setattr(ConfigManager, "get_config_value", fake_config)
    monkeypatch.setattr(main, "_debug", lambda _message: None)

    main.KoeApp.on_transcription_complete(fake, "Do not copy me")

    assert fake.copied == []
    assert fake.key_listener.starts == 1
    assert fake.suppress_current_result is False


def test_failed_snippet_keeps_error_card_without_completion_sound(monkeypatch):
    import main

    class Status:
        current_status = "error"

        def isVisible(self):
            return True

        def updateStatus(self, _status):
            pytest.fail("an error card must not be changed to complete")

    class Listener:
        def start(self):
            pass

    class FakeApp:
        recording_start_time = 1.0
        processing_result = False
        suppress_current_result = False
        status_window = Status()
        key_listener = Listener()

    monkeypatch.setattr(main, "play_sound_file", lambda *_args: pytest.fail("failure played completion sound"))
    monkeypatch.setattr(main.ConfigManager, "get_config_value", lambda *_keys: True)
    app = FakeApp()
    main.KoeApp.on_transcription_complete(app, "")
    assert app.processing_result is False
    assert app.recording_start_time is None


def test_completion_sound_is_short_and_bounded():
    sound_path = Path(__file__).parent.parent.parent / "assets" / "beep.wav"
    with wave.open(str(sound_path), "rb") as sound:
        duration = sound.getnframes() / sound.getframerate()
        samples = array("h", sound.readframes(sound.getnframes()))

    assert 0.2 <= duration <= 0.8
    assert max(abs(sample) for sample in samples) / 32768 < 0.75


def test_transcribe_window_asks_for_no_names_at_all(qapp):
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    # Your name comes from Settings; the other party comes from the recording's
    # filename. A name field here cannot describe a room of three speakers, so
    # there is deliberately none.
    # The only line edit is the read-only file display.
    edits = window.findChildren(QLineEdit)
    assert len(edits) == 1 and edits[0].isReadOnly()
    assert not hasattr(window, "owner_input")
    assert not hasattr(window, "other_input")
    window.close()


def test_speaker_choice_is_a_toggle_not_a_dropdown(qapp):
    from PyQt5.QtWidgets import QComboBox
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    assert window.findChildren(QComboBox) == []
    assert window._speaker_mode() == "single"
    window.multi_speaker_toggle.setChecked(True)
    assert window._speaker_mode() == "multi"
    window.close()


def test_transcribe_button_stays_disabled_until_a_file_is_chosen(qapp, tmp_path):
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    assert window.state == window.IDLE
    assert window.transcribe_button.isEnabled() is False
    assert window.folder_button.isHidden() is True
    assert window.transcript_button.isHidden() is True
    window.close()


def test_footer_shows_open_actions_only_after_success(qapp):
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()

    class FakeResult:
        output_dir = Path(".")
        transcript_pdf = Path("transcript.pdf")
        transcript_md = Path("transcript.md")
        attribution = "channel"
        reused = False
        warnings: list = []

    window.finished(FakeResult)

    assert window.state == window.DONE
    assert window.transcribe_button.isHidden() is True
    assert window.folder_button.isHidden() is False
    assert window.transcript_button.isHidden() is False
    window.close()


def test_failure_keeps_transcribe_available_and_shows_readable_text(qapp):
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    window.failed(
        "Could not read x.mp4: Invalid data found when processing input. " * 20
    )

    assert window.status_area.isHidden() is False
    # Status is text with colour, not another bordered box.
    assert window.findChildren(QFrame, "statusCard") == []
    assert window.status_title.text() == "Transcription failed"
    assert len(window.status_detail.text()) <= 220
    assert window.status_detail.text().endswith("…")
    window.close()


def test_settings_exposes_the_transcript_summary_default(qapp, monkeypatch):
    from ui.settings_window import SettingsWindow

    saved = {}
    window = SettingsWindow()
    monkeypatch.setattr(
        window, "_schedule_save", lambda *args: saved.setdefault("scheduled", True)
    )
    window.default_summary_checkbox.setChecked(True)
    window._save_values()

    from utils import ConfigManager

    assert ConfigManager.get_config_value("transcript_options", "default_summary") is True
    window.close()


def test_transcribe_window_has_no_summary_toggle(qapp):
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    assert not hasattr(window, "summary_checkbox")
    window.close()


def test_transcribe_window_follows_the_settings_summary_default(qapp, monkeypatch):
    from utils import ConfigManager
    from ui.transcribe_window import TranscribeWindow

    window = TranscribeWindow()
    monkeypatch.setitem(
        ConfigManager.get_instance().config["transcript_options"],
        "default_summary",
        True,
    )
    assert window._summary_enabled() is True

    monkeypatch.setitem(
        ConfigManager.get_instance().config["transcript_options"],
        "default_summary",
        False,
    )
    assert window._summary_enabled() is False
    window.close()


def test_choosing_a_file_does_not_probe_on_the_ui_thread(qapp, monkeypatch, tmp_path):
    """ffprobe must not run inline: that is what froze the window."""
    import ui.transcribe_window as tw

    source = tmp_path / "clip.ogg"
    source.write_bytes(b"x")
    calls = []

    class FakeProbe(tw.ProbeWorker):
        def run(self):  # noqa: D401 - never touches the real binary
            calls.append("probed")

    monkeypatch.setattr(tw, "ProbeWorker", FakeProbe)

    window = tw.TranscribeWindow()
    window.select_file(source)

    # The window returns immediately; the probe is owned by a worker.
    assert window.probe_worker is not None
    assert window.transcribe_button.isEnabled() is False
    window.probe_worker.wait(2000)
    assert calls == ["probed"]
    window.close()


def test_tray_entries_read_as_plain_actions(qapp):
    """Menu wording is user-facing copy: noun + verb, no product jargon."""
    import inspect
    import re

    source = inspect.getsource(__import__("main"))
    labels = re.findall(r'QAction\("([^"]+)"', source)

    joined = " ".join(labels)
    assert "Record meeting" in joined
    assert "Transcribe file" in joined
    assert "Scribe meeting" not in joined
    assert "Transcribe recording" not in joined


def test_settings_save_keeps_config_edits_made_while_koe_runs(qapp):
    import yaml

    from paths import config_path
    from ui.settings_window import SettingsWindow

    window = SettingsWindow()
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A correction added by hand after Koe loaded its settings.
    path.write_text(
        "transcription_options:\n  corrections:\n    coi: Koe\n", encoding="utf-8"
    )
    window.user_name_input.setText("Alex Autosave")
    window._save_values()

    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["transcription_options"]["corrections"] == {"coi": "Koe"}
    assert saved["profile"]["user_name"] == "Alex Autosave"
    assert window.save_status_label.text() == "Saved"
    window.close()


def test_settings_refuses_to_overwrite_an_unreadable_config(qapp):
    from paths import config_path
    from ui.settings_window import SettingsWindow

    window = SettingsWindow()
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    broken = "transcription_options:\n  corrections: [unclosed\n"
    path.write_text(broken, encoding="utf-8")
    window._save_values()

    assert path.read_text(encoding="utf-8") == broken
    assert window.save_status_label.text() == "Couldn’t Save"
    window.close()
