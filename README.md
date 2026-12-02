# <img src="assets/koe-icon.png" alt="Koe app icon" width="36" align="absmiddle">&nbsp;Koe

**Instant voice snippets and diarised meeting transcripts straight from the Windows tray.**

[![Windows tests](https://github.com/wadyatalkinabewt/koe/actions/workflows/tests.yml/badge.svg)](https://github.com/wadyatalkinabewt/koe/actions/workflows/tests.yml) &nbsp; Windows&nbsp;11 · Python&nbsp;3.13 · ElevenLabs&nbsp;Scribe&nbsp;v3 · MIT&nbsp;/&nbsp;GPLv3

Koe started as a way to remove typing as the bottleneck when working with large language models. Bind a hotkey or a mouse side button, press once to start speaking, press again when finished, and paste the transcribed text straight from the clipboard into an LLM composer.

Speed is only part of why that works well. Typing encourages deliberate, compressed phrasing, which suits tight instructions. When a task is more open-ended, talking out loud lets you work through context, trade-offs, and nuances as they come to mind. Modern LLMs handle natural, unfiltered reasoning well, and giving them the full thought process often produces stronger results than a short typed prompt.

From there, Koe grew to cover meetings too, recording microphone and Windows system audio together into speaker-labelled transcripts and optional summaries.

## How it works

### Snippets

<p align="center">
  <img src="assets/readme/snippet.png" alt="Koe Snippet floating status card moving from Listening to Transcribing and pasting a dictated prompt into an agent composer" width="100%">
</p>

- **Press-to-toggle hotkey:** `Ctrl+Shift+Space` by default (configurable in Settings). Press once to listen, press again to transcribe, apply local spelling corrections, append a trailing space, and copy to the clipboard.
- **Mouse button or macro binding:** Map a mouse side button, macro pad key, or Stream Deck button either to your hotkey chord or to `.\.venv\Scripts\pythonw.exe run.py --snippet`, which toggles capture on the running tray process over localhost without opening a console window.
- **Scribe v3 dictation request:** Calls ElevenLabs **Scribe v3** (`scribe_v3`) with `no_verbatim=true` and word timestamps disabled to avoid alignment latency on dictation.
- **Rolling Markdown history:** Saves the latest 25 snippets in `Snippets/` (`snippet_1.md` through `snippet_25.md`) so dictated prompts stay recoverable if the clipboard is overwritten before pasting.

### Scribe

<p align="center">
  <img src="assets/readme/scribe.png" alt="Koe Scribe desktop window recording an online two-person meeting alongside live meeting notes" width="100%">
</p>

- **Explicit mode choice:** Open **Record meeting...** from the tray menu and choose **Online** or **In person**, then **2 participants** or **3+ participants**.
- **One aligned mono upload:** Mixes microphone and Windows WASAPI loopback audio onto a single 16 kHz mono timeline before uploading once to Scribe v3 (`use_multi_channel=false`), keeping speakers in sync without billing twice.
- **Grounded speaker attribution:** Online modes use local microphone energy to identify your voice (and map the second speaker in 1-on-1 calls). In-person modes treat the microphone as a shared room and keep neutral speaker labels unless the optional OpenRouter pass validates a name from exact transcript quotes.
- **PDF and Markdown output:** Writes `transcript.pdf` and `transcript.md` (with any live meeting notes appended) to `Documents\Koe\Scribe`. When `OPENROUTER_API_KEY` is configured, also writes `summary.pdf` and `summary.md` (`Summary`, `Key Decisions`, `Topics Discussed`, `Action Items`, `Open Questions`).

<p align="center">
  <img src="assets/readme/transcript.png" alt="Example Koe Scribe speaker-labelled transcript PDF" width="49%">&nbsp;<img src="assets/readme/summary.png" alt="Example Koe Scribe structured summary PDF" width="49%">
</p>

### Transcribe file

- **Existing audio or video:** Open **Transcribe file...** from the tray menu (or call `transcribe_recording` in `recording_transcript.py`) to decode any `ffmpeg`-supported file into `Documents\Koe\Transcripts` with the same Markdown and PDF output.
- **Stereo channel attribution:** When a stereo recording separates speakers onto left and right channels, Koe reads speaker turns directly from channel energy and skips diarisation; mono or correlated stereo files fall back to Scribe v3 diarisation.

## Setup

Koe targets **Windows 11** and **Python 3.13**.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

First launch prompts for:

1. **Your name** (used to label your speaker turns in transcripts).
2. **ElevenLabs API key:** Create a key in the [ElevenLabs console](https://elevenlabs.io/app/api/api-keys) with only **Speech to Text → Access** enabled. User, History, and admin permissions are not needed, and setup checks Speech to Text access without spending credits.
3. **OpenRouter API key (optional):** Create a key on [OpenRouter](https://openrouter.ai/workspaces/default/keys) to enable structured meeting summaries (`google/gemini-4-hydrogen` with medium reasoning). Without it, Scribe finishes in transcript-only mode.

**Transcribe file** also requires `ffmpeg` and `ffprobe` on `PATH`; Snippets and Scribe do not.

Source runs store `.env`, `config.yaml`, `logs/`, and `Snippets/` inside the checkout; packaged builds store runtime config under `%LOCALAPPDATA%\Koe` and snippets under `Documents\Koe\Snippets`. Meeting and file transcripts always write to `%USERPROFILE%\Documents\Koe`.

## Local vocabulary corrections

Speech-to-text often spells project names, tools, or people inconsistently. Add case-insensitive exact-token replacements to your local `config.yaml` (`<checkout>\config.yaml` for source runs, `%LOCALAPPDATA%\Koe\config.yaml` when packaged):

```yaml
transcription_options:
  corrections:
    ack me: Acme
    pie cute: PyQt5
```

Matches ignore case and always output the configured target spelling. Koe re-reads `corrections` automatically whenever `config.yaml` changes, so edits apply on the next transcription without restarting the app, and your dictionary stays local rather than being sent to a provider.

## Audio handling, retries, and privacy

- **In-memory snippet audio:** Normal snippet recordings stay in memory and are never written to disk. Cancelling a recording or hitting a failed transcription atomically writes one `logs/recoverable-snippet.wav` so long dictation is not lost; starting the next snippet deletes that file.
- **Bounded snippet retries:** Snippet uploads share a three-attempt budget per audio chunk across the initial upload, a 15-second slow-request hedge, one pre-upload connection retry, and transient ElevenLabs busy (`429`) retries.
- **Immediate remote deletion:** Every decoded ElevenLabs response is deleted from ElevenLabs using `DELETE /v1/speech-to-text/transcripts/{transcription_id}`. Snippets copy text to the clipboard immediately while deletion finishes in the background; Scribe deletes before completing the job.
- **Optional meeting audio:** Raw meeting WAVs (`microphone.wav` and `meeting-audio.wav`) are deleted after document generation unless **Save Scribe meeting audio** is turned on in Settings. Temporary audio is preserved if transcription fails.
- **OpenRouter boundary:** OpenRouter is called only when summary generation is enabled and an API key is present. Requests set `provider.zdr=true`, which follows your OpenRouter account Safety Retention settings. If OpenRouter fails, Koe keeps the completed transcript and skips summary files cleanly.

See the [operator guide](docs/OPERATOR_GUIDE.md) for detailed runtime behaviour and the [development guide](docs/DEVELOPMENT.md) for module boundaries and verification commands.

## Licence

Koe's original source code is released under the [MIT License](LICENSE). Because Koe links against the GPLv3 build of PyQt5, any combined Koe and PyQt5 binary distribution is governed by the [GNU General Public License v3](COPYING.GPL-3.0). Third-party dependencies retain their respective licences; see [Riverbank Computing](https://www.riverbankcomputing.com/software/pyqt) for PyQt licensing details.
