# Development

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Runtime boundary

Koe is a Windows-only tray application. Source runs resolve private runtime data
from the checkout; frozen builds resolve it from the current Windows user
profile. Tests override both locations with `KOE_APPDATA_DIR` and
`KOE_DOCUMENTS_DIR` so they never touch real settings or recordings.

Source-run private state:

```text
<checkout>\.env
<checkout>\config.yaml
<checkout>\logs\
<checkout>\.scribe_temp\
<checkout>\Snippets\
```

Durable documents resolve to the user's Documents folder in source and packaged
runs alike, so they survive a checkout being moved or rebuilt:

```text
%USERPROFILE%\Documents\Koe\Scribe\
%USERPROFILE%\Documents\Koe\Transcripts\
```

Do not commit or rewrite those paths. Before restarting a running source
instance, confirm that no snippet or Scribe recording is active.

## Source map

- `run.py`: setup gate and application bootstrap.
- `src/commands.py`: single-instance shortcut command channel.
- `src/paths.py`: source and packaged runtime locations.
- `src/crash_log.py`: unhandled-exception and native-fault logging to
  `logs/crash.log` for every Koe process.
- `src/debug_log.py`: the single writer for `logs/debug.log` (dated,
  millisecond lines; 1 MB rotation keeping four backups), shared by the tray,
  child windows and headless pipelines.
- `src/main.py`: tray, hotkey, clipboard, and Scribe launch lifecycle.
- `src/result_thread.py`: snippet capture and transcription lifecycle.
- `src/microphone_mute.py`: Windows mute control for the selected snippet input.
- `src/snippet_http.py`: per-request HTTPS stage timing for snippet uploads.
- `src/transcription.py`: ElevenLabs Scribe v3 client, shared Snippet
  retry/slow-request recovery coordinator, custom corrections, and rotating
  snippet storage.
- `src/meeting/capture.py`: microphone/loopback capture and mono mixing.
- `src/meeting/app.py`: Scribe UI and single-upload worker.
- `src/meeting/transcript.py`: Markdown transcript rendering.
- `src/meeting/transcript_pdf.py`: PDF transcript rendering.
- `src/meeting/summarizer.py`: optional OpenRouter summary client.
- `src/meeting/summary_pdf.py`: PDF summary rendering.
- `src/recording_transcript.py`: headless transcription of existing audio files
  (ffmpeg decode, filename convention, channel attribution, documents).
- `src/ui/theme.py`: shared dark-slate/indigo/coral tokens and Qt stylesheets.
- `src/ui/setup_window.py`: first-run ElevenLabs and optional OpenRouter onboarding.
- `src/ui/settings_window.py`: autosaving desktop preferences dialog.
- `src/ui/status_window.py`: compact always-on-top snippet status pill.
- `src/ui/transcribe_window.py`: desktop window over `recording_transcript.py`.
- `src/config_schema.yaml`: preference schema.

## Invariants

- ElevenLabs Scribe v3 (`scribe_v3`) is the sole speech-to-text backend across
  Snippets, Scribe, and file transcription.
- First-run setup persists `ELEVENLABS_API_KEY` only after verifying Speech to
  Text access against ElevenLabs' batch Scribe token endpoint.
- `ELEVENLABS_API_KEY` and `OPENROUTER_API_KEY` remain distinct:
  `OPENROUTER_API_KEY` is optional post-processing configuration and is never
  used as a speech-to-text key.
- Every ElevenLabs request uses `no_verbatim=true`.
- Normal Snippet audio never persists to disk. Cancellation or a failed
  transcription may retain one verified `logs/recoverable-snippet.wav`, which
  the next Snippet start deletes. Saving recovery audio makes no provider
  request; failure notifications report the save outcome and deletion warning.
- ElevenLabs Snippets share three attempts per ten-minute audio chunk across
  the initial upload, one optional 15-second pending-request hedge, one
  immediate pre-upload connect-timeout retry, and sequential retries for
  pre-upload DNS/refused/unreachable failures and transient-429 responses.
  Sequential DNS/refused and busy retries wait 5/10 seconds before attempts
  2/3, respecting a longer `Retry-After`.
  Only `system_busy` and `too_many_concurrent_requests` are eligible 429 codes;
  no new retry starts while another request for that chunk is pending. Retried
  requests do not get their own hedge. Earlier completed chunks are not resent.
- Snippet `transcribe(..., status_callback=...)` passes ElevenLabs recovery
  state through the ResultThread signal to the card. `retrying` is sticky until
  completion/failure and dismissible without stopping work. All processing
  states preserve fixed card/control geometry and the recording duration.
- Scribe sends one aligned mono upload with `use_multi_channel=false`.
- OpenRouter post-processing uses `google/gemini-4-hydrogen` with explicit
  `reasoning.effort=medium` for meeting and recording summaries. Requests retain
  `provider.zdr=true`; routing follows the account/guardrail Safety Retention
  choice, so this is not an independent strict-zero-retention guarantee. There
  is no automatic privacy downgrade or model fallback. A missing key skips that
  optional stage; a provider failure leaves the transcript as the sole
  deliverable and never produces a diagnostic `summary.pdf` or `summary.md`.
- Successfully decoded ElevenLabs responses are deleted by transcription ID.
- Settings autosave must not restart Koe or interrupt active audio.
- Existing recordings are decoded with ffmpeg to one 16 kHz mono upload. When
  the stereo channels carry genuinely different signals, speakers are attributed
  from channel energy and ElevenLabs is not asked to diarize; correlated
  channels fall back to diarization. A segment whose left/right margin is too
  small keeps the previous speaker instead of flipping on cross-talk.
- Recording transcription is idempotent: an existing `transcript.md` is reused
  unless the caller forces a new run.
- `ffmpeg` and `ffprobe` must be on `PATH` for recording transcription; the
  module raises a clear error rather than decoding silently.
- `transcription_options.corrections` is re-read from the private config on
  each transcription, keyed by the file's modification stamp and size. Editing
  the dictionary therefore takes effect on the next Snippet or Scribe run
  without a restart; an absent, unreadable, or malformed file falls back to the
  in-memory config instead of failing transcription.

## Verification

Run focused tests for changed behaviour, then:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$files = @('run.py') + (Get-ChildItem src -Recurse -Filter *.py | ForEach-Object FullName)
.\.venv\Scripts\python.exe -m py_compile $files
git diff --check
```

`pytest.ini` pins collection to `tests`, so a bare `pytest -q` measures only
Koe's suite regardless of what sits in ignored scratch folders. Use pytest's
reported test count for the current checkout; dated private receipts
may describe older counts. Add `testpaths` coverage rather than relying on
root-directory collection.
