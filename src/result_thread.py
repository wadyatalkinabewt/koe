import os
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue

import numpy as np
import sounddevice as sd
from PyQt5.QtCore import QMutex, QThread, pyqtSignal

from microphone_mute import ensure_microphone_unmuted
from paths import logs_dir, snippet_recovery_path
from transcription import transcribe
from utils import ConfigManager

# Debug logging to file with rotation
_DEBUG_LOG = logs_dir() / "debug.log"
_DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
_MAX_LOG_SIZE = 1 * 1024 * 1024  # 1MB
_HOST_API_PRIORITY = {
    "Windows WASAPI": 0,
    "Windows DirectSound": 1,
    "MME": 2,
    "Windows WDM-KS": 3,
}


# Show the Listening card even if a device opens but delivers no audio.
_LISTENING_FALLBACK_SECONDS = 1.0
_ONSET_SECONDS = 0.3


def _log_onset_level(audio_data: np.ndarray, sample_rate: int) -> None:
    """Log whether speech was already under way when capture began.

    An opening level close to the whole-snippet level means the speaker was
    talking before the first captured sample, i.e. words were clipped.
    """
    if audio_data.size == 0 or not sample_rate:
        return
    onset = audio_data[: int(sample_rate * _ONSET_SECONDS)].astype(np.float32)
    whole = audio_data.astype(np.float32)
    _debug(
        f"  Onset level: first {int(_ONSET_SECONDS * 1000)} ms "
        f"rms={np.sqrt(np.mean(onset**2)):.0f}, "
        f"whole snippet rms={np.sqrt(np.mean(whole**2)):.0f}"
    )


def _rotate_log_if_needed():
    """Rotate debug.log if it exceeds max size."""
    try:
        if _DEBUG_LOG.exists() and _DEBUG_LOG.stat().st_size > _MAX_LOG_SIZE:
            backup = _DEBUG_LOG.with_suffix(".log.1")
            if backup.exists():
                backup.unlink()
            _DEBUG_LOG.rename(backup)
    except OSError:
        pass


def _debug(msg: str):
    """Write debug message to file with timestamp."""
    _rotate_log_if_needed()
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    try:
        with open(_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {msg}\n")
    except OSError:
        pass


def _discard_previous_snippet_recovery() -> None:
    """Remove the one recovery WAV when a new Snippet actually begins."""
    path = snippet_recovery_path()
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _debug(f"  Could not remove previous Snippet recovery: {exc}")


def _save_snippet_recovery(audio_data, sample_rate: int | None) -> Path | None:
    """Atomically retain one valid mono WAV after cancellation or failure."""
    if audio_data is None or not sample_rate:
        return None
    audio = np.asarray(audio_data, dtype="<i2").reshape(-1)
    if audio.size == 0:
        return None

    destination = snippet_recovery_path()
    temporary = destination.with_suffix(".tmp.wav")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(temporary), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(sample_rate))
            wav_file.writeframes(audio.tobytes())
        with wave.open(str(temporary), "rb") as wav_file:
            if (
                wav_file.getnchannels() != 1
                or wav_file.getsampwidth() != 2
                or wav_file.getframerate() != int(sample_rate)
                or wav_file.getnframes() != audio.size
                or wav_file.readframes(audio.size) != audio.tobytes()
            ):
                raise OSError("Snippet recovery WAV verification failed")
        os.replace(temporary, destination)
        return destination
    except (OSError, wave.Error) as exc:
        _debug(f"  Could not save Snippet recovery: {exc}")
        return None
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _normalise_sound_device(device):
    """Convert numeric device config strings to PortAudio device indexes."""
    if device in (None, "", "null"):
        return None
    if isinstance(device, str):
        try:
            return int(device)
        except ValueError:
            return device
    return device


def _input_device_candidates(preferred_device=None):
    """Return input devices to try, preferring current host defaults."""
    seen = set()
    candidates = []

    def add(device):
        key = ("default", None) if device is None else ("device", str(device))
        if key in seen:
            return
        seen.add(key)
        candidates.append(device)

    preferred_device = _normalise_sound_device(preferred_device)
    if preferred_device is not None:
        add(preferred_device)

    try:
        hostapis = list(sd.query_hostapis())
        devices = list(enumerate(sd.query_devices()))

        # Try each host API's current default before arbitrary endpoints. This
        # keeps a disconnected-but-still-enumerated microphone from beating the
        # webcam (or any other device) Windows has just promoted to default.
        for _api_index, hostapi in sorted(
            enumerate(hostapis),
            key=lambda item: _HOST_API_PRIORITY.get(item[1].get("name", ""), 99),
        ):
            default_input = hostapi.get("default_input_device")
            try:
                default_input = int(default_input)
            except (TypeError, ValueError):
                continue
            if default_input < 0 or default_input >= len(devices):
                continue
            if int(devices[default_input][1].get("max_input_channels") or 0) > 0:
                add(default_input)

        def sort_key(item):
            idx, info = item
            try:
                api_name = hostapis[int(info.get("hostapi", -1))].get("name", "")
            except (IndexError, TypeError, ValueError):
                api_name = ""
            return (
                _HOST_API_PRIORITY.get(api_name, 99),
                not bool(info.get("name")),
                str(info.get("name", "")).lower(),
                idx,
            )

        for idx, info in sorted(devices, key=sort_key):
            if int(info.get("max_input_channels") or 0) > 0:
                add(idx)
    except Exception as e:
        _debug(f"  Could not enumerate fallback input devices: {e}")

    # Retain the PortAudio-wide default as a final compatibility fallback. On
    # Windows this is commonly the legacy MME endpoint, so it must not precede
    # an available WASAPI device.
    add(None)

    return candidates


def _refresh_input_devices() -> bool:
    """Refresh PortAudio's device/default snapshot between snippet streams."""
    terminate = getattr(sd, "_terminate", None)
    initialize = getattr(sd, "_initialize", None)
    if not callable(terminate) or not callable(initialize):
        _debug("  Audio device refresh unavailable; using current PortAudio state")
        return False

    terminated = False
    try:
        # sounddevice initializes PortAudio once at import time. WASAPI default
        # changes made after Koe starts are not visible until that snapshot is
        # rebuilt. A ResultThread calls this before opening its only stream.
        terminate()
        terminated = True
        initialize()
        _debug("  Audio device list refreshed")
        return True
    except Exception as exc:
        _debug(f"  Audio device refresh failed: {exc}")
        if terminated:
            try:
                # Leave sounddevice usable if a transient refresh failed.
                initialize()
                _debug("  PortAudio reinitialized after refresh failure")
            except Exception as recovery_exc:
                _debug(f"  PortAudio recovery failed: {recovery_exc}")
        return False


def _wasapi_default_input_device():
    """Return the Windows WASAPI default capture device index when available."""
    try:
        for hostapi in sd.query_hostapis():
            if hostapi.get("name") != "Windows WASAPI":
                continue
            device = hostapi.get("default_input_device")
            if device is not None and int(device) >= 0:
                return int(device)
    except Exception as e:
        _debug(f"  Could not resolve WASAPI default input: {e}")
    return None


def _device_sample_rate(device, fallback: int = 48000) -> int:
    """Return an endpoint's native/default rate without forcing legacy resampling."""
    try:
        info = (
            sd.query_devices(kind="input")
            if device is None
            else sd.query_devices(device)
        )
        if isinstance(info, dict):
            rate = int(round(float(info.get("default_samplerate") or 0)))
            if rate > 0:
                return rate
    except Exception as e:
        _debug(f"  Could not read sample rate for {_device_label(device)}: {e}")
    return int(fallback)


def _device_label(device):
    if device is None:
        return "default"
    try:
        info = sd.query_devices(device)
        return f"{device} ({info.get('name', 'unknown')})"
    except Exception:
        return str(device)


def _device_host_api(device) -> str:
    try:
        info = sd.query_devices(device)
        hostapi = sd.query_hostapis(info.get("hostapi", -1))
        return str(hostapi.get("name") or "unknown")
    except Exception:
        return "unknown"


def _preferred_capture_device(wasapi_default):
    """Resolve the live capture endpoint for the current Windows default."""
    return wasapi_default


def _wasapi_stream_settings(device):
    """Enable WASAPI format/channel conversion for shared-mode stereo inputs."""
    if _device_host_api(device) != "Windows WASAPI":
        return None
    wasapi_settings = getattr(sd, "WasapiSettings", None)
    if not callable(wasapi_settings):
        return None
    try:
        return wasapi_settings(auto_convert=True)
    except Exception as exc:
        _debug(
            f"  Could not configure WASAPI auto-convert for {_device_label(device)}: {exc}"
        )
        return None


def _unmute_input_device(device):
    """Unmute only this capture endpoint, resolving legacy APIs conservatively."""
    if device is None:
        raise RuntimeError("The selected microphone has no device index")
    info = sd.query_devices(device)
    if int(info.get("max_input_channels") or 0) <= 0:
        raise RuntimeError("The selected device is not a microphone")
    if _device_host_api(device) == "Windows WASAPI":
        wasapi_device = device
    else:
        name = " ".join(str(info.get("name") or "").casefold().split())
        matches = [
            index for index, candidate in enumerate(sd.query_devices())
            if name
            and int(candidate.get("max_input_channels") or 0) > 0
            and " ".join(str(candidate.get("name") or "").casefold().split()) == name
            and _device_host_api(index) == "Windows WASAPI"
        ]
        if len(matches) != 1:
            raise RuntimeError("Cannot uniquely identify this microphone's Windows mute control")
        wasapi_device = matches[0]
    changed = ensure_microphone_unmuted(sd._libname, wasapi_device)
    _debug(
        f"  Windows microphone mute: {'cleared' if changed else 'already unmuted'} "
        f"({_device_label(wasapi_device)})"
    )


def _open_input_stream(sound_device, callback, fallback_rate: int = 48000):
    """Open an input stream at the selected endpoint's native sample rate."""
    last_error = None
    for device in _input_device_candidates(sound_device):
        sample_rate = _device_sample_rate(device, fallback=fallback_rate)
        frame_size = max(1, int(round(sample_rate * 0.03)))
        stream_kwargs = {
            "samplerate": sample_rate,
            "channels": 1,
            "dtype": "int16",
            "blocksize": frame_size,
            "device": device,
            "callback": callback,
        }
        extra_settings = _wasapi_stream_settings(device)
        if extra_settings is not None:
            stream_kwargs["extra_settings"] = extra_settings
        try:
            stream = sd.InputStream(**stream_kwargs)
            _debug(f"  Audio stream selected: {_device_label(device)}")
            return stream, getattr(stream, "device", device), sample_rate, frame_size
        except Exception as e:
            last_error = e
            _debug(f"  Audio stream failed for {_device_label(device)}: {e}")

    if last_error:
        raise last_error
    raise RuntimeError("No input audio devices found")


class ResultThread(QThread):
    """
    A thread class for handling audio recording, transcription, and result processing.

    This class manages the entire process of:
    1. Recording audio from the microphone
    2. Detecting speech and silence
    3. Saving the recorded audio as numpy array
    4. Transcribing the audio
    5. Emitting the transcription result

    Signals:
        statusSignal: Emits the current status of the thread (e.g., 'recording', 'transcribing', 'idle')
        resultSignal: Emits the transcription result
    """

    statusSignal = pyqtSignal(str)
    resultSignal = pyqtSignal(str)
    errorSignal = pyqtSignal(str)  # Emits error message for notifications
    cancelledSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.is_recording = False
        self.is_running = True
        self.sample_rate = None
        self.cancel_requested = False
        self.mutex = QMutex()
        # Created on the hotkey press; capture latency is measured from here.
        self._requested_at = time.perf_counter()

    def stop_recording(self, reason: str = "unspecified"):
        """Stop the current recording session."""
        self.mutex.lock()
        was_recording = self.is_recording
        self.is_recording = False
        self.mutex.unlock()
        _debug(
            f"ResultThread.stop_recording(reason={reason!r}, "
            f"was_recording={was_recording})"
        )

    def stop(self):
        """Stop the entire thread execution."""
        _debug("ResultThread.stop() called - setting is_running=False")
        self.mutex.lock()
        self.is_running = False
        self.mutex.unlock()
        # Don't emit statusSignal here - the status window may already be closed
        # by the cancel handler, and emitting to a closed window can crash.
        # Don't use wait() here - it blocks the main thread and prevents
        # signal processing, causing a deadlock when the worker thread
        # tries to emit resultSignal. Let the thread finish naturally.

    def cancel_recording(self):
        """Stop without transcription; the captured audio is retained once."""
        _debug("ResultThread.cancel_recording() called")
        self.mutex.lock()
        self.cancel_requested = True
        self.is_running = False
        self.is_recording = False
        self.mutex.unlock()

    def run(self):
        """Main execution method for the thread."""
        _debug("ResultThread.run() STARTED")
        audio_data = (
            None  # Initialize before try so except handler can always reference it
        )
        transcription_in_progress = False
        try:
            if not self.is_running:
                _debug("  Early exit: is_running=False")
                if self.cancel_requested:
                    self.cancelledSignal.emit()
                return

            _discard_previous_snippet_recovery()
            self.mutex.lock()
            self.is_recording = True
            self.mutex.unlock()

            # The Listening card is shown by _record_audio() once the microphone
            # is actually delivering audio, so speech prompted by the card is
            # never spoken into a stream that has not started yet.
            ConfigManager.console_print("Recording...")
            _debug("  Starting _record_audio()")
            audio_data = self._record_audio()
            _debug(
                f"  _record_audio() returned: {type(audio_data)}, size={audio_data.size if audio_data is not None else 'None'}"
            )

            if self.cancel_requested:
                recovery = _save_snippet_recovery(audio_data, self.sample_rate)
                if recovery:
                    _debug(f"  Snippet cancelled: recovery saved to {recovery}")
                else:
                    _debug("  Snippet cancelled before recoverable audio was captured")
                self.cancelledSignal.emit()
                return

            if not self.is_running:
                _debug("  Early exit after recording: is_running=False")
                # Emit empty result so status window gets closed properly
                self.resultSignal.emit("")
                return

            if audio_data is None:
                _debug("  Recording too short, emitting empty result")
                # Recording too short - emit empty result and close
                self.resultSignal.emit("")
                return

            _debug("  Emitting 'transcribing' status")
            self.statusSignal.emit("transcribing")
            ConfigManager.console_print("Transcribing...")

            # Time the transcription process
            _debug("  Starting transcription...")
            start_time = time.time()
            transcription_in_progress = True
            result = transcribe(
                audio_data,
                sample_rate=self.sample_rate or 16000,
                status_callback=self.statusSignal.emit,
            )
            transcription_in_progress = False
            end_time = time.time()

            transcription_time = end_time - start_time
            _debug(
                f"  Transcription done in {transcription_time:.2f}s, result length={len(result)}"
            )
            ConfigManager.console_print(
                f"Transcription completed in {transcription_time:.2f} seconds. Post-processed line: {result}"
            )

            # Always emit result after transcription completes, even if cancelled
            # (the user still deserves the clipboard copy and completion feedback)
            _debug("  Emitting result signal")
            self.resultSignal.emit(result)
            _debug("  Result signal emitted successfully")

        except Exception as e:
            _debug(f"  EXCEPTION: {e}")
            _debug(f"  Traceback: {traceback.format_exc()}")
            traceback.print_exc()

            error_msg = str(e) if str(e) else "Transcription failed"
            if transcription_in_progress:
                recovery = _save_snippet_recovery(
                    audio_data, self.sample_rate or 16000
                )
                if recovery:
                    _debug(f"  Snippet transcription failed: recovery saved to {recovery}")
                    error_msg = (
                        f"Audio saved to {recovery}. "
                        "Copy or recover it before starting another Snippet; "
                        f"the next Snippet deletes it.\n{error_msg}"
                    )
                else:
                    error_msg = f"Could not save recovery audio.\n{error_msg}"
            self.errorSignal.emit(error_msg)
            self.statusSignal.emit("error")
            self.resultSignal.emit("")
        finally:
            _debug("  Calling stop_recording()")
            self.stop_recording(reason="thread cleanup")
            _debug("ResultThread.run() FINISHED")

    def _ms_since_request(self) -> float:
        return (time.perf_counter() - self._requested_at) * 1000

    def _record_audio(self):
        """
        Record audio from the microphone in memory.

        :return: numpy array of audio data, or None if the recording is too short
        """
        _debug("  _record_audio() entered")
        try:
            _refresh_input_devices()
            wasapi_default = _wasapi_default_input_device()
            preferred_device = _preferred_capture_device(wasapi_default)
            _debug(
                "  Windows default input: "
                f"device={_device_label(wasapi_default)}, "
                f"host_api={_device_host_api(wasapi_default)}"
            )
            _debug(
                "  Current capture target: "
                f"device={_device_label(preferred_device)}, "
                f"host_api={_device_host_api(preferred_device)}"
            )

            recording = []

            audio_queue: Queue[np.ndarray] = Queue()
            callback_error = [None]  # Mutable container to capture callback errors
            # PortAudio status flags (overflow etc.). Logged after capture: the
            # real-time callback must not do file I/O.
            callback_statuses: list[str] = []

            def audio_callback(indata, frames, time_info, status):
                try:
                    if status:
                        callback_statuses.append(str(status))
                    if indata is None or len(indata) == 0:
                        return  # Skip empty frames
                    audio_queue.put(indata[:, 0].copy())
                except Exception as e:
                    callback_error[0] = str(e)

            def process_frame(frame):
                if frame is None or len(frame) == 0:
                    return

                frame = np.asarray(frame, dtype=np.int16)
                recording.append(frame)

            _debug("  Opening audio stream...")
            stream, selected_device, self.sample_rate, frame_size = _open_input_stream(
                preferred_device,
                audio_callback,
            )
            try:
                _unmute_input_device(selected_device)
            except Exception as exc:
                stream.close()
                raise RuntimeError(
                    "Could not confirm the microphone is unmuted in Windows. "
                    "Check its mute setting and try again. " + str(exc)
                ) from exc
            _debug(
                "  Capture configured: "
                f"device={_device_label(selected_device)}, "
                f"host_api={_device_host_api(selected_device)}, "
                f"sample_rate={self.sample_rate}, frame_size={frame_size}, "
                f"{self._ms_since_request():.0f} ms after hotkey"
            )
            if selected_device != preferred_device:
                _debug(
                    f"  Using fallback input device: {_device_label(selected_device)}"
                )

            with stream:
                stream_started_at = time.perf_counter()
                _debug(
                    "  Audio stream started "
                    f"{self._ms_since_request():.0f} ms after hotkey, "
                    "entering recording loop"
                )
                listening_shown = False

                def show_listening(reason: str) -> None:
                    nonlocal listening_shown
                    listening_shown = True
                    _debug(
                        f"  {reason} {self._ms_since_request():.0f} ms after "
                        "hotkey; showing Listening"
                    )
                    self.statusSignal.emit("recording")

                while self.is_running and self.is_recording:
                    # Check for callback errors
                    if callback_error[0]:
                        _debug(f"  Callback error: {callback_error[0]}")
                        break

                    if (
                        not listening_shown
                        and time.perf_counter() - stream_started_at
                        >= _LISTENING_FALLBACK_SECONDS
                    ):
                        # A silent device still needs a visible, cancellable card.
                        show_listening("No audio yet")

                    # Use timeout so we can check is_recording flag regularly.
                    try:
                        frame = audio_queue.get(timeout=0.1)
                    except Empty:
                        continue

                    if not listening_shown:
                        show_listening("First audio")
                    process_frame(frame)

                    # Drain any backlog so callback bursts do not overwrite audio.
                    while True:
                        try:
                            queued_frame = audio_queue.get_nowait()
                        except Empty:
                            break
                        process_frame(queued_frame)

                _debug(
                    "  Recording loop exited "
                    f"(is_running={self.is_running}, is_recording={self.is_recording}, "
                    f"callback_error={callback_error[0]!r})"
                )

                # Capture frames already delivered by the audio callback before
                # the stream closes. Without this, the last callback burst can be
                # dropped when the user presses the stop hotkey.
                flush_deadline = time.monotonic() + 0.25
                flushed_frames = 0
                while time.monotonic() < flush_deadline:
                    try:
                        frame = audio_queue.get(timeout=0.03)
                    except Empty:
                        continue
                    process_frame(frame)
                    flushed_frames += 1

                while True:
                    try:
                        frame = audio_queue.get_nowait()
                    except Empty:
                        break
                    process_frame(frame)
                    flushed_frames += 1

                if flushed_frames:
                    _debug(f"  Flushed {flushed_frames} queued audio frames after stop")

            _debug("  Audio stream closed")
            if callback_statuses:
                _debug(
                    f"  Audio callback reported {len(callback_statuses)} status "
                    f"flag(s): {sorted(set(callback_statuses))}"
                )
            audio_data = (
                np.concatenate(recording).astype(np.int16, copy=False)
                if recording
                else np.array([], dtype=np.int16)
            )
            duration = len(audio_data) / self.sample_rate
            _log_onset_level(audio_data, self.sample_rate)

            ConfigManager.console_print(
                f"Recording finished. Size: {audio_data.size} samples, Duration: {duration:.2f} seconds"
            )
            _debug(f"  Recording finished: {audio_data.size} samples, {duration:.2f}s")

            if (duration * 1000) < 100:
                ConfigManager.console_print("Discarded due to being too short.")
                _debug("  Recording too short, returning None")
                return None

            return audio_data
        except Exception as e:
            _debug(f"  _record_audio() EXCEPTION: {e}")
            _debug(f"  Traceback: {traceback.format_exc()}")
            raise
