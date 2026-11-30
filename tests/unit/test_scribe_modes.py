import shutil
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


def _write_wav(path: Path, frames: int = 1600, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(np.full(frames, value, dtype=np.int16).tobytes())


def _assert_pdf(path: Path) -> None:
    contents = path.read_bytes()
    assert contents.startswith(b"%PDF-")
    assert len(contents) > 3_000


def _run_summary_worker(tmp_path, monkeypatch, *, api_key, analyze):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, value=1800)
    _write_wav(loopback, value=900)
    monkeypatch.setattr(
        transcription,
        "transcribe_file_segments",
        lambda *_args, **_kwargs: [
            {
                "start": 0.0,
                "end": 0.5,
                "text": "Transcript survives.",
                "label": "Speaker 1",
            }
        ],
    )
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker", lambda *_args: "Speaker 1"
    )
    monkeypatch.setattr("meeting.app.wav_has_meaningful_audio", lambda *_args: True)
    if api_key is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", api_key)
    if analyze is None:
        monkeypatch.setattr(
            summarizer,
            "SummarizerClient",
            lambda *_args, **_kwargs: pytest.fail(
                "Missing OpenRouter configuration must skip the summarizer"
            ),
        )
    else:
        monkeypatch.setattr(summarizer.SummarizerClient, "analyze", analyze)

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Summary Contract",
        meeting_mode=MODE_ONLINE_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 9, 1, 9, 0),
    )
    completed = []
    errors = []
    statuses = []
    worker.done_signal.connect(
        lambda folder, summary, status: completed.append((folder, summary, status))
    )
    worker.error_signal.connect(errors.append)
    worker.status_signal.connect(statuses.append)
    worker.run()
    meeting_dir = tmp_path / "Meetings" / "26_09_01_Summary_Contract"
    return meeting_dir, source_dir, completed, errors, statuses


def test_group_folder_component_uses_underscores():
    from meeting.app import _sanitize

    assert _sanitize("Management Meeting", underscores=True) == "Management_Meeting"
    assert _sanitize("Jordan", underscores=False) == "Jordan"


def test_unique_labels_puts_owner_first_and_preserves_library_names():
    from meeting.app import _unique_labels

    segments = [
        {"start": 0.2, "label": "Speaker 1"},
        {"start": 0.4, "label": "Omar"},
        {"start": 0.6, "label": "Speaker 1"},
    ]
    assert _unique_labels(segments, "Alex") == ["Alex", "Speaker 1", "Omar"]


def test_audio_archive_is_all_or_nothing(tmp_path, monkeypatch):
    from meeting.app import _persist_meeting_audio

    source_dir = tmp_path / "source"
    meeting_dir = tmp_path / "meeting"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic)
    _write_wav(loopback, value=900)
    meeting_dir.mkdir()

    real_copy2 = shutil.copy2
    copy_count = 0

    def fail_second_copy(source, destination):
        nonlocal copy_count
        copy_count += 1
        if copy_count == 2:
            raise OSError("simulated disk failure")
        return real_copy2(source, destination)

    monkeypatch.setattr("meeting.app.shutil.copy2", fail_second_copy)
    with pytest.raises(OSError, match="simulated disk failure"):
        _persist_meeting_audio(mic, loopback, meeting_dir)

    assert mic.exists() and loopback.exists()
    assert not (meeting_dir / "microphone.wav").exists()
    assert not (meeting_dir / "meeting-audio.wav").exists()


def test_group_worker_sends_one_mixed_request_and_saves_original_sources(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic)
    _write_wav(loopback)
    captured = {}

    def fake_file_transcription(file_path, **kwargs):
        captured["file_path"] = Path(file_path)
        captured.update(kwargs)
        return [
            {"start": 0.0, "end": 0.5, "text": "Welcome.", "label": "Speaker 1"},
            {"start": 1.1, "end": 1.5, "text": "Morning.", "label": "Omar"},
        ]

    monkeypatch.setattr(
        transcription, "transcribe_file_segments", fake_file_transcription
    )
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker", lambda *_args: "Speaker 1"
    )
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Management Meeting",
        meeting_mode=MODE_ONLINE_GROUP,
        notes_text="Decision made.",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 13, 9, 0),
        save_audio=True,
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_13_Management_Meeting"
    assert captured == {
        "file_path": source_dir / "meeting-mix.wav",
        "label": "Speaker",
        "diarize": True,
        "use_speaker_library": False,
        "num_speakers": None,
    }
    assert (meeting_dir / "transcript.md").exists()
    _assert_pdf(meeting_dir / "transcript.pdf")
    summary = meeting_dir / "summary.pdf"
    assert summary.exists()
    assert summary.read_bytes().startswith(b"%PDF-")
    assert (meeting_dir / "microphone.wav").exists()
    assert (meeting_dir / "meeting-audio.wav").exists()
    transcript = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    assert "Alex" in transcript and "Omar" in transcript
    assert "## Notes" in transcript and "Decision made." in transcript
    assert not (meeting_dir / "notes.md").exists()
    assert not mic.exists() and not loopback.exists()


def test_group_worker_applies_contextual_names_to_transcript_and_summary(
    tmp_path,
    monkeypatch,
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, value=1800)
    _write_wav(loopback, value=900)

    monkeypatch.setattr(
        transcription,
        "transcribe_file_segments",
        lambda *_args, **_kwargs: [
            {"start": 0.0, "end": 0.5, "text": "Welcome.", "label": "Speaker 1"},
            {
                "start": 0.6,
                "end": 1.0,
                "text": "Thanks, Shaun.",
                "label": "Speaker 2",
            },
        ],
    )
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker",
        lambda *_args: "Speaker 1",
    )
    monkeypatch.setattr("meeting.app.wav_has_meaningful_audio", lambda *_args: True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_analyze(_self, document, *, speaker_labels, **_kwargs):
        assert "**[00:00] Shaun**: Welcome." in document
        assert "**[00:00] Speaker 1**: Thanks, Shaun." in document
        assert speaker_labels == ["Shaun", "Speaker 1"]
        return summarizer.MeetingAnalysis(
            summary="# Summary\n\nJessica (OT) confirmed the next step.\n",
            speaker_mapping={"Speaker 1": "Jessica (OT)"},
        )

    monkeypatch.setattr(summarizer.SummarizerClient, "analyze", fake_analyze)

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Shaun",
        meeting_subject="Context Meeting",
        meeting_mode=MODE_ONLINE_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 8, 20, 9, 0),
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_08_20_Context_Meeting"
    transcript = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    summary = (meeting_dir / "summary.md").read_text(encoding="utf-8")
    assert "Shaun" in transcript
    assert "Jessica (OT)" in transcript
    assert "Speaker 1" not in transcript
    assert "Jessica (OT)" in summary
    _assert_pdf(meeting_dir / "transcript.pdf")
    _assert_pdf(meeting_dir / "summary.pdf")
    assert not (meeting_dir / ".transcript-contextual.pdf").exists()


def test_group_worker_http_boundary_is_one_mono_non_multichannel_upload(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, frames=3200, value=1800)
    _write_wav(loopback, frames=4800, value=900)
    requests_seen = []

    class FakeResponse:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "words": [
                    {
                        "type": "word",
                        "text": "Hello.",
                        "start": 0.0,
                        "end": 0.2,
                        "speaker_id": "speaker_0",
                    }
                ]
            }

    def fake_post(url, *, headers, files, data, timeout):
        _name, audio_file, mime = files["file"]
        original_position = audio_file.tell()
        with wave.open(audio_file, "rb") as wav_file:
            metadata = {
                "channels": wav_file.getnchannels(),
                "rate": wav_file.getframerate(),
                "frames": wav_file.getnframes(),
            }
        audio_file.seek(original_position)
        requests_seen.append(
            {
                "url": url,
                "has_key": bool(headers.get("xi-api-key")),
                "mime": mime,
                "data": list(data),
                **metadata,
            }
        )
        return FakeResponse()

    monkeypatch.setattr(transcription, "_api_key_from_env", lambda *_names: "test-key")
    monkeypatch.setattr(transcription.requests, "post", fake_post)
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Management Meeting",
        meeting_mode=MODE_ONLINE_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 15, 9, 0),
    )

    worker.run()

    assert len(requests_seen) == 1
    request = requests_seen[0]
    assert request["has_key"] is True
    assert request["mime"] == "audio/wav"
    assert request["channels"] == 1
    assert request["rate"] == 16000
    assert request["frames"] == 4800
    assert ("use_multi_channel", "false") in request["data"]
    assert ("diarize", "true") in request["data"]
    assert not any(key == "use_speaker_library" for key, _value in request["data"])
    assert "Alex" in (
        tmp_path / "Meetings" / "26_07_15_Management_Meeting" / "transcript.md"
    ).read_text(encoding="utf-8")
    _assert_pdf(
        tmp_path / "Meetings" / "26_07_15_Management_Meeting" / "transcript.pdf"
    )


def test_group_worker_always_writes_markdown_when_loopback_stream_is_empty(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic)
    _write_wav(loopback, frames=0)
    errors = []
    completed = []

    monkeypatch.setattr(
        transcription,
        "transcribe_file_segments",
        lambda *_args, **_kwargs: [
            {"start": 0.0, "end": 0.5, "text": "Solo update.", "label": "Speaker 1"}
        ],
    )
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker", lambda *_args: "Speaker 1"
    )
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Management Meeting",
        meeting_mode=MODE_ONLINE_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 14, 9, 0),
    )
    worker.error_signal.connect(errors.append)
    worker.done_signal.connect(
        lambda folder, summary, status: completed.append((folder, summary, status))
    )

    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_14_Management_Meeting"
    assert errors == []
    assert len(completed) == 1
    _assert_pdf(meeting_dir / "transcript.pdf")
    _assert_pdf(meeting_dir / "summary.pdf")
    assert (meeting_dir / "transcript.md").is_file()
    assert (meeting_dir / "summary.md").is_file()
    assert not (meeting_dir / "notes.md").exists()
    assert not source_dir.exists()


def test_missing_openrouter_key_completes_with_transcript_only(tmp_path, monkeypatch):
    from meeting.app import SUMMARY_NOT_CONFIGURED

    meeting_dir, source_dir, completed, errors, statuses = _run_summary_worker(
        tmp_path,
        monkeypatch,
        api_key=None,
        analyze=None,
    )

    _assert_pdf(meeting_dir / "transcript.pdf")
    assert (meeting_dir / "transcript.md").is_file()
    assert not (meeting_dir / "summary.pdf").exists()
    assert not (meeting_dir / "summary.md").exists()
    assert completed == [(str(meeting_dir), "", SUMMARY_NOT_CONFIGURED)]
    assert errors == []
    assert "Generating summary..." not in statuses
    assert not source_dir.exists()


def test_openrouter_failure_completes_without_diagnostic_summary(
    tmp_path, monkeypatch
):
    from meeting.app import SUMMARY_FAILED

    diagnostic = "provider diagnostic must not become a meeting document"

    def fail_summary(*_args, **_kwargs):
        raise RuntimeError(diagnostic)

    meeting_dir, source_dir, completed, errors, statuses = _run_summary_worker(
        tmp_path,
        monkeypatch,
        api_key="test-key",
        analyze=fail_summary,
    )

    _assert_pdf(meeting_dir / "transcript.pdf")
    transcript_markdown = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    assert diagnostic not in transcript_markdown
    assert not (meeting_dir / "summary.pdf").exists()
    assert not (meeting_dir / "summary.md").exists()
    assert completed == [(str(meeting_dir), "", SUMMARY_FAILED)]
    assert errors == []
    assert "Generating summary..." in statuses
    assert not source_dir.exists()


def test_successful_openrouter_summary_creates_summary_documents(
    tmp_path, monkeypatch
):
    from meeting import summarizer
    from meeting.app import SUMMARY_READY

    summary_markdown = "# Summary Contract\n\n## Summary\n\nDone.\n"

    def make_summary(*_args, **_kwargs):
        return summarizer.MeetingAnalysis(
            summary=summary_markdown,
            speaker_mapping={},
        )

    meeting_dir, source_dir, completed, errors, statuses = _run_summary_worker(
        tmp_path,
        monkeypatch,
        api_key="test-key",
        analyze=make_summary,
    )

    _assert_pdf(meeting_dir / "transcript.pdf")
    _assert_pdf(meeting_dir / "summary.pdf")
    assert (meeting_dir / "summary.md").read_text(encoding="utf-8") == summary_markdown
    assert completed == [
        (str(meeting_dir), str(meeting_dir / "summary.pdf"), SUMMARY_READY)
    ]
    assert errors == []
    assert "Generating summary..." in statuses
    assert not source_dir.exists()


def test_in_person_worker_uses_shared_mic_and_omits_silent_loopback(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_IN_PERSON_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, frames=16000, value=1800)
    _write_wav(loopback, frames=16000, value=1)
    captured = {}

    def fake_file_segments(file_path, **kwargs):
        captured["file_path"] = Path(file_path)
        captured.update(kwargs)
        with wave.open(str(file_path), "rb") as wav_file:
            captured["peak"] = int(
                np.max(
                    np.abs(
                        np.frombuffer(
                            wav_file.readframes(wav_file.getnframes()),
                            dtype=np.int16,
                        )
                    )
                )
            )
        return [
            {"start": 0.0, "end": 0.4, "text": "Morning.", "label": "Speaker 1"},
            {"start": 0.5, "end": 0.9, "text": "Hello.", "label": "Speaker 2"},
        ]

    monkeypatch.setattr(transcription, "transcribe_file_segments", fake_file_segments)
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker",
        lambda *_args: pytest.fail("In-person mode must not force a host label"),
    )
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Shaun",
        meeting_subject="Planning Session",
        meeting_mode=MODE_IN_PERSON_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 27, 9, 0),
        save_audio=True,
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_27_Planning_Session"
    assert captured["file_path"] == source_dir / "meeting-mix.wav"
    assert captured["diarize"] is True
    assert captured["use_speaker_library"] is False
    assert captured["peak"] > 1000
    transcript = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    _assert_pdf(meeting_dir / "transcript.pdf")
    assert "Speaker 1" in transcript and "Speaker 2" in transcript
    assert "Shaun" not in transcript
    assert (meeting_dir / "microphone.wav").exists()
    assert not (meeting_dir / "meeting-audio.wav").exists()
    assert not source_dir.exists()


def test_in_person_worker_retains_meaningful_loopback(tmp_path, monkeypatch):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_IN_PERSON_GROUP, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, frames=16000, value=1200)
    _write_wav(loopback, frames=16000, value=900)

    monkeypatch.setattr(
        transcription,
        "transcribe_file_segments",
        lambda *_args, **_kwargs: [
            {"start": 0.0, "end": 0.5, "text": "Room.", "label": "Speaker 1"},
            {"start": 0.6, "end": 1.0, "text": "Call.", "label": "Speaker 2"},
        ],
    )
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker",
        lambda *_args: pytest.fail("In-person mode must not force a host label"),
    )
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Shaun",
        meeting_subject="Hybrid Workshop",
        meeting_mode=MODE_IN_PERSON_GROUP,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 27, 10, 0),
        save_audio=True,
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_27_Hybrid_Workshop"
    assert (meeting_dir / "microphone.wav").exists()
    assert (meeting_dir / "meeting-audio.wav").exists()


def test_in_person_one_on_one_uses_known_owner_label_to_name_other_speaker(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_IN_PERSON_ONE_ON_ONE, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic, frames=16000, value=1800)
    _write_wav(loopback, frames=16000, value=1)
    captured = {}

    def fake_file_segments(file_path, **kwargs):
        captured.update(kwargs)
        return [
            {"start": 0.0, "end": 0.5, "text": "Morning.", "label": "Shaun"},
            {"start": 0.6, "end": 1.0, "text": "Hello.", "label": "Speaker 7"},
        ]

    monkeypatch.setattr(transcription, "transcribe_file_segments", fake_file_segments)
    monkeypatch.setattr(
        "meeting.app.identify_microphone_speaker",
        lambda *_args: pytest.fail("In-person mode must not force a host label"),
    )
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Shaun",
        meeting_subject="Supplier Catch-up",
        meeting_mode=MODE_IN_PERSON_ONE_ON_ONE,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 27, 11, 0),
        participant_name="Virginia",
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_27_Supplier_Catch-up"
    assert captured["diarize"] is True
    assert captured["use_speaker_library"] is False
    assert captured["num_speakers"] == 2
    transcript = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    assert "Shaun" in transcript and "Virginia" in transcript
    assert "Speaker 1" not in transcript


def test_one_on_one_does_not_guess_when_owner_is_not_recognized():
    from meeting.app import _label_one_on_one

    segments = [
        {"start": 0.0, "end": 0.5, "text": "Morning.", "label": "Speaker 1"},
        {"start": 0.6, "end": 1.0, "text": "Hello.", "label": "Speaker 2"},
    ]

    assert _label_one_on_one(segments, "Shaun", "Virginia") == segments


def test_online_one_on_one_worker_diarizes_and_does_not_save_audio(
    tmp_path, monkeypatch
):
    import transcription
    from meeting import summarizer
    from meeting.app import MODE_ONLINE_ONE_ON_ONE, MeetingWorker

    source_dir = tmp_path / "temp"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic)
    _write_wav(loopback)
    calls = []

    def fake_file_segments(file_path, **kwargs):
        calls.append((Path(file_path), kwargs))
        return [
            {"start": 0.0, "end": 0.5, "text": "Hello.", "label": "Alex"},
            {"start": 0.6, "end": 1.0, "text": "Hi.", "label": "Jordan"},
        ]

    monkeypatch.setattr(transcription, "transcribe_file_segments", fake_file_segments)
    monkeypatch.setattr(
        summarizer.SummarizerClient,
        "analyze",
        lambda _self, _doc, **_kwargs: summarizer.MeetingAnalysis(
            summary="# Summary\n",
            speaker_mapping={},
        ),
    )

    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Invoice Workflow",
        meeting_mode=MODE_ONLINE_ONE_ON_ONE,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 13, 9, 0),
        save_audio=False,
        participant_name="Jordan",
    )
    worker.run()

    meeting_dir = tmp_path / "Meetings" / "26_07_13_Invoice Workflow"
    assert len(calls) == 1
    assert calls[0][0] == source_dir / "meeting-mix.wav"
    assert calls[0][1] == {
        "label": "Speaker",
        "diarize": True,
        "use_speaker_library": False,
        "num_speakers": 2,
    }
    assert (meeting_dir / "transcript.md").exists()
    _assert_pdf(meeting_dir / "transcript.pdf")
    transcript = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
    assert "Alex" in transcript and "Jordan" in transcript
    assert not (meeting_dir / "microphone.wav").exists()
    assert not (meeting_dir / "meeting-audio.wav").exists()


def test_no_speech_retry_preserves_reserved_meeting_folder_and_local_audio(
    tmp_path, monkeypatch
):
    import transcription
    from meeting.app import MODE_ONLINE_ONE_ON_ONE, MeetingWorker

    source_dir = tmp_path / "attempt"
    mic = source_dir / "mic.wav"
    loopback = source_dir / "loopback.wav"
    _write_wav(mic)
    _write_wav(loopback)
    reserved_dir = tmp_path / "Meetings" / "26_07_14_Jordan"
    reserved_dir.mkdir(parents=True)
    marker = reserved_dir / "existing.txt"
    marker.write_text("keep", encoding="utf-8")
    errors = []

    monkeypatch.setattr(
        transcription, "transcribe_file_segments", lambda *_args, **_kwargs: []
    )
    worker = MeetingWorker(
        mic_wav=mic,
        loopback_wav=loopback,
        user_name="Alex",
        meeting_subject="Jordan",
        meeting_mode=MODE_ONLINE_ONE_ON_ONE,
        notes_text="",
        output_root=tmp_path / "Meetings",
        started_at=datetime(2026, 7, 14, 9, 0),
        meeting_dir=reserved_dir,
    )
    worker.error_signal.connect(errors.append)

    worker.run()

    assert len(errors) == 1
    assert errors[0].startswith("No speech detected in either stream.")
    assert str(source_dir) in errors[0]
    assert marker.read_text(encoding="utf-8") == "keep"
    assert reserved_dir.exists()
    assert mic.exists()
    assert loopback.exists()
    assert (source_dir / "meeting-mix.wav").exists()


def test_summary_pdf_failure_keeps_both_transcript_documents(tmp_path, monkeypatch):
    from meeting import summarizer, summary_pdf
    from meeting.app import SUMMARY_FAILED

    def broken_render(*_args, **_kwargs):
        raise RuntimeError("reportlab exploded")

    monkeypatch.setattr(summary_pdf, "render_summary_pdf", broken_render)
    meeting_dir, _source_dir, completed, errors, _statuses = _run_summary_worker(
        tmp_path,
        monkeypatch,
        api_key="test-key",
        analyze=lambda *_a, **_k: summarizer.MeetingAnalysis(
            summary="# Summary Contract\n\n## Summary\n\nDone.\n",
            speaker_mapping={},
        ),
    )

    _assert_pdf(meeting_dir / "transcript.pdf")
    assert "Transcript survives." in (meeting_dir / "transcript.md").read_text(
        encoding="utf-8"
    )
    assert not (meeting_dir / "summary.pdf").exists()
    assert not (meeting_dir / "summary.md").exists()
    assert completed == [(str(meeting_dir), "", SUMMARY_FAILED)]
    assert errors == []
