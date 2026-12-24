# Zero Voice — Architecture (0.1.0)

Legend: **[V]** verified (measured, or from an official source) · **[E]** estimate, or to verify at install / implementation.
Companion docs: UI_DESIGN.md (interface), INSPECTOR.md (quality checking), INSTALLER.md (Setup).

This is the original design document plus notes on what was implemented. Labels such as "Phase 6B" and "M4" are
internal development milestones; source comments use them too.

## 1. Desktop technology decision

| Option | Fit with tested Python backend | Audio / waveform | Toolchain cost | Licence | Verdict |
|---|---|---|---|---|---|
| **PySide6 (Qt 6 Widgets)** | Same language; calls the backend directly, or runs it as a worker over QProcess | Custom QPainter waveform with a peak pyramid; QUndoStack, docks, menus and toolbars built in | One pip package, **PySide6-Essentials ≈ 76 MB** [V] | LGPL-3.0 (dynamic linking OK) [V] | **Chosen** |
| React + TypeScript + Tauri 2 | Still needs a Python sidecar and IPC; two languages | wavesurfer.js (BSD) is good | Needs Rust + MSVC build tools (not installed [V]) plus Node | MIT/Apache | Rejected: two stacks, new system toolchain |
| React + TypeScript + Electron | Same sidecar cost | as above | Node present [V]; ~150 MB runtime per app [E] | MIT | Rejected: heavier, two stacks, no benefit for a Python AI core |
| Open-source editors (Audacity/Tenacity fork, Ardour; JUCE) | C++; AI stack still separate | Full editors | Huge codebases | GPL / AGPL-or-commercial | Rejected: licence and maintenance burden |
| External Audacity only | Zero Voice becomes a generator; editing happens in Audacity | Audacity | User installs Audacity (not installed [V]) | GPL (separate program, OK) | **Kept as interop** ("Edit in Audacity"), not as the editor |

**Why PySide6.** A single language reuses every tested module unchanged (engines, presets, inspector, mastering). Qt
Widgets gives a native-feeling desktop: an Audacity-style menu bar, toolbars, dockable panels, shortcuts, undo stack,
settings and process management. Nothing has to be built in Rust or Node. The waveform editor is a custom widget either
way. Painting min/max peaks per pixel from a cached pyramid is a few hundred lines and scales to hours of audio [E].
Multi-track later is more tracks in the same widget (or a QGraphicsView), not a new stack.

**Audio I/O.** **sounddevice** (PortAudio, MIT [E: verify at install]) handles playback and recording through a
callback stream fed with numpy buffers. That gives sample-accurate playhead position, a WASAPI default and recording
from the same API. QtMultimedia is **not** in PySide6-Essentials (it is in the ~100 MB Addons wheel [V]), so it is not used.
- File formats: soundfile/libsndfile (BSD, already used) for WAV/FLAC; FFmpeg (already installed [V]) for MP3 and
  other formats.
- DSP and mastering: the existing FFmpeg filter chain. Spotify's pedalboard is not used (GPL).

## 2. Process architecture

```
┌──────────────────────── UI process (envs\app, PySide6; never imports torch) ───────────────────────┐
│ MainWindow · timeline/waveform · script editor · panels · project model + undo · player/recorder  │
│ WorkerClient (QProcess, JSON lines over stdin/stdout; no network port) · resource monitor         │
└───────────────┬───────────────────────────────────────────────────────────────────────────────────┘
                │ requests {id, op, params} / events {id, type: progress|result|error|state|log}
┌───────────────▼──────────── Engine worker (envs\qwen3tts, long-lived) ─────────────────────────────┐
│ Job queue (one GPU job at a time) · Qwen3TTSEngine (fast CUDA-graph default; stock fallback)       │
│ presets · TakeStore regeneration · mastering/export (FFmpeg) · OpenVoice/VoiceDesign (v0.2)       │
│ idle timer → unload · cancel flag checked between sentences · heartbeat with VRAM/RAM             │
└───────────────┬───────────────────────────────────────────────────────────────────────────────────┘
                │ subprocess per inspection batch (after Qwen is unloaded)
┌───────────────▼──────────── Inspector (envs\whisper, short-lived) ─────────────────────────────────┐
│ faster-whisper large-v3 → <file>.asr.json; process exit frees ~4 GB VRAM                          │
└───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Requirement | Mechanism |
|---|---|
| UI never blocks | All AI and FFmpeg work runs in the worker; the UI receives events through Qt signals. Waveform peaks are computed in a QThreadPool task. |
| Persistent voice engine | The worker loads Qwen on first generate (or when the user opens the Generate view) and keeps it loaded. The voice prompt swap costs 0.004 s [V]. |
| Sequential GPU loading | The worker unloads Qwen before starting Whisper or OpenVoice. One large model at a time; peak ≈ 4.5 GB [V]. |
| Whisper isolated | Existing `zv_transcribe.py` subprocess in `envs\whisper` (unchanged). |
| Progress | Events per sentence: `{done, total, audio_s, rtf}`. RTF 0.77 [V], so the first sentence arrives in about 1–5 s. |
| Cancellation | A soft cancel takes effect at the next sentence boundary and keeps completed takes. A hard cancel kills and restarts the worker, which frees VRAM. |
| Resource monitoring | Worker heartbeat every 2 s with torch VRAM and RSS. The UI runs `nvidia-smi --query-gpu=…` every 2 s only while the status panel is visible. |
| Auto unload | Idle timeout (default 10 min, in Settings), on project close, and before Whisper runs. |
| Stable fallback | A Settings toggle restarts the worker with `ZV_ENGINE_STOCK=1`. The engine also falls back automatically if graph capture or the version guard fails [V]. |
| Crash safety | If the worker exits unexpectedly, the UI marks the job failed and restarts the worker. Takes on disk are never lost because they are written atomically. |

**Protocol (v1).** Ops: `ping`, `status`, `load`, `unload`, `list_voices`, `list_presets`, `generate` (project, units,
preset, expert params), `regenerate` (bounds), `inspect` (units or files), `approve`/`reject`, `master` (preset),
`export` (format, path), `cancel` (job id), `shutdown`. Every job event carries `job_id`. The protocol has a version
field so the UI and worker can refuse to run against a mismatched peer.

**Implemented in M4–M5:** `app/generation.py` (generation, take decisions, inspect, regenerate; each one undo step
that restores timeline and `takes.json` together), `app/production.py` (timeline mix renders, master/export via the
worker, stems + labels + `.lof`), `app/panels/{script,expert,takes,inspector,mastering}.py`, `app/dialogs.py`.
Mix renders and stems are numpy work in the UI's thread pool; FFmpeg mastering/export stay in the worker.

**Implemented in M3:** `project/{model,edit_ops,mix,peaks,sources}.py` (pure, Qt-free) and `app/{editor.py,
timeline/view.py,audio/player.py}`. Deviation from the §4 plan: the undo commands live in `app/editor.py` and are snapshot
commands (each stores the previous and next immutable Project), which makes undo exact by construction. The timeline
source cache is global, content-addressed and memory-mapped (`cache/timeline/<key>.48k.f32`, raw stereo float32); M6 save copies sources into the project's `audio/`.

**Implemented in M2** (`src/zerovoice/app/`): the UI drives the worker through `WorkerClient` (stdlib `subprocess`,
not QProcess, so the suspended start → Job Object → resume sequence stays possible), wrapped by `WorkerBridge`,
which re-emits reader-thread events as Qt signals on the GUI thread. Start and restart run in the thread pool, so the
GUI never blocks on the worker.

**Implemented in M1** (`src/zerovoice/worker/`, launcher `scripts/zv_worker.py`; details in `protocol.py`):
- **Immediate ops** are answered by the reader thread: `ping`, `status`, `cancel`, `set_idle_timeout`, `shutdown`.
- **Job ops** are queued and run one at a time on the main thread: `list_voices`, `list_presets`, `load`, `unload`,
  `project_new`, `project_info`, `generate_units`, `check`, `regenerate`, `decide`, `restore_units` (undo/redo of decisions; added in M4), `compare`, `assemble`,
  `inspect_file`, `master`, `export`.
- **Stdin EOF** (the UI has gone) cancels the running job at its next safe point, unloads the model and exits.
- **Windows pipe rules [V]:**
  - The worker keeps private, non-inheritable copies of the stdin/stdout pipes.
  - It points fd 0 at NUL and fd 1 at stderr.
  - Otherwise any child process (for example qwen-tts's SoX probe at import) blocks in CreateProcess while the reader
    thread waits on stdin. The M1 test hit exactly this deadlock before the fix.
  - Library chatter on stdout goes to stderr (a log file); the protocol stream carries only JSON lines.

### Cancellation and process lifetime (for the UI)

| | Soft cancel (`cancel` op) | Hard cancel (`WorkerClient.hard_kill()`) |
|---|---|---|
| Stops | At the next safe point: before the next sentence, or immediately while Whisper runs (child killed) | Immediately: the whole worker tree is terminated through its Job Object |
| Use when | Default "Stop" button | Single-pass clips (one long render has no safe point), a hung worker, or "Stop now" |
| Keeps | All finished takes, inspections and approvals | Same: every write is atomic, so finished files are complete and `takes.json` is valid |
| Loses | Nothing | Only the take that was being rendered |
| After | Worker stays loaded and ready | `restart()`: new worker in ~2 s; the model loads again on the next job (~7 s) |

UI rule: the Stop button sends a soft cancel. If the job is single-pass, or no `cancelled` event arrives within 5 s,
show **Stop now**, which runs `hard_kill()` and then `restart()`.

**Process tree.** UI → venv launcher → worker interpreter → (Whisper launcher → Whisper interpreter, FFmpeg).
- **App-side job.** `WorkerClient.start()` launches the worker suspended, assigns it to a kill-on-close Job Object,
  then resumes it, so no process escapes the job. `hard_kill()` = TerminateJobObject. If the app crashes, Windows
  closes the job handle and the tree is killed.
- **Worker-side job.** At start the worker calls `proc.contain_self()`, so its children die even if only the worker
  interpreter crashes.

**Data safety.**
- Takes, final mixes, masters and exports are written to a `<name>.partial.<ext>` file and renamed into place in one
  step (`os.replace`).
- `takes.json` is replaced the same way, with a short retry if a reader holds it open.
- Leftover `.partial` files are deleted before the next generation or assembly.
- A take file is referenced in `takes.json` only after it is complete.
- Generation refuses to write over a referenced take or into an approved unit.
- Compare files are disposable derivatives.

## 3. Data model and project format

- **Project = folder `<name>.zvproj\`** containing:
  - `project.json` (versioned): tracks, clips, settings, voice, preset
  - `takes.json`: the existing TakeStore of units, takes, approvals, locks and logs
  - `audio\`: takes, recordings and imports
  - `renders\`: mixes, masters and exports
- **Non-destructive editing.**
  - A clip is `{source file, src_in, src_out, track, position, gain}`.
  - Cut, copy, paste, trim, split and delete only change clip metadata; source audio is never modified (project rule).
  - Undo/redo wraps these edits as QUndoCommands over pure-Python edit operations, which are unit-tested without Qt.
- **Sample rates.** Generation is 24 kHz native [V]. The timeline works at 48 kHz float32 internally: native takes are
  resampled once into the project cache, and the originals are kept. Exports default to 48 kHz/24-bit (project rule).
- **Voices.** Read from `voice_samples\<speaker>\…` (profile and consent record). The UI shows the consent status
  and refuses voices that have no consent record.
- **Privacy.** By default, projects live in the `projects` folder, which Git ignores. No network calls;
  the offline flags are set in the worker.

## 4. Module structure (v0.1)

```
src/zerovoice/
  app/                      # UI process only (PySide6); must not import torch
    main.py                 # entry: QApplication, theme, MainWindow
    mainwindow.py actions.py theme.py settings.py
    worker_client.py        # QProcess JSON-lines client, job model, restart
    monitor.py              # status bar: engine state, VRAM, CPU/RAM
    audio/player.py audio/recorder.py audio/peaks.py
    timeline/view.py timeline/track.py timeline/ruler.py timeline/selection.py
    panels/script.py panels/voice.py panels/expert.py panels/inspector.py
    panels/mastering.py panels/takes.py panels/queue.py
    dialogs/export.py dialogs/settings.py dialogs/new_project.py
    commands.py             # QUndoCommand wrappers over project.edit_ops
  project/                  # pure Python, testable without Qt or torch
    model.py edit_ops.py store.py (save/load .zvproj) mix.py (render tracks to numpy)
  worker/                   # runs in envs\qwen3tts
    server.py               # stdin/stdout loop, queue, cancel, idle unload, heartbeat
    jobs.py                 # generate/regenerate/inspect/master/export, refactored from scripts/zv_inspect.py
  export.py                 # WAV/FLAC/MP3 via FFmpeg, stems, Audacity package
  (existing, unchanged) engines/ inspector/ presets.py mastering.py text.py audio_io.py perf.py
scripts/zv_inspect.py       # CLI kept; becomes a thin wrapper over worker/jobs.py
ZeroVoice.lnk               # launcher: envs\app\Scripts\pythonw.exe -m zerovoice.app.main (no console)
```

### M6 additions (implemented)
- `project/store.py`: `project.json` (format `zerovoice.project` v1: timeline with sources as relative paths + UI state); external audio copied into `audio\`; load verifies source hashes.
- `app/session.py`: Save / Save As / Open / Recent / Close, unsaved-changes prompt (clean = undo stack clean).
- `app/audio/recorder.py`: PortAudio input stream → queue → writer thread (float WAV, `.partial` then rename); injectable stream/prober for tests.
- `app/batch.py`: sequential per-script pipeline of existing worker jobs (`project_new` → `regenerate` → `assemble(master)` → `export`); no new worker ops.
- `app/panels/steps.py`: Beginner step bar (state derived from the project; gating only in Beginner mode).
- Worker always runs offline (`HF_HUB_OFFLINE` etc. set by `scripts/zv_worker.py`, reported in `hello.offline`).

### Phase 6A additions (implemented)
- `app/icons.py` + `app/assets/icons/*.svg` (original, theme-recoloured) · `app/assets/branding/` (official logo, Phase 6G: `ZeroVoice.ico` = window/taskbar/shortcut and future exe/installer icon, `ZeroVoice-logo.png` = About box; process AppUserModelID `ZeroVoice.ZeroVoice.App` so the taskbar shows it, not Python's).
- `app/transport.py`: LevelMeter (player block peaks / recorder input), clock in the Transport toolbar.
- `project/model.Track` gains `gain_db`, `pan`, `mute`, `solo` (balance pan, centre = unity); `project/mix.render`
  applies them; defaults are bit-identical. Timeline headers edit them (undoable).
- Settings: `ui/auto_fit`, `workflow/auto_inspect`, `workflow/auto_master`.

### Phase 6B additions (implemented)
- `postfx.py`: non-destructive post-processing (FFmpeg rubberband tempo/pitch with formants preserved, volume, trim)
  into `takes/fx/<take>.<settings-hash>.wav`; per-unit pauses (`unit_pauses`). Settings in takes.json (`post`,
  per-unit `post`/`gen`); defaults = nothing derived (bit-identical). Worker `set_delivery`; `project_info` returns
  each take's `play` file and each unit's `pause_after_s`; `assemble` and the timeline use them.
- `accent.py` + worker `accent_takes`: EXPERIMENTAL Phase 3C pipeline A (VoiceDesign → OpenVoice, tau 0.3,
  WavMark), models loaded one at a time; takes added with `accent`, excluded from auto-selection.
- `user_presets.py`: custom presets in `config/user_presets.json`; factory presets read-only.
- `voices.py`: `write_consent`, `new_profile_files`; worker `create_voice` (x-vector prompt, SHA-256) and `voice_test`.
- `text.py`: `paragraph_ends`, `delivery_hints` (advice only).

### Phase 6I-A inspector reliability
- `inspector/textnorm.canonical` (both sides): number/money phrasing equivalence; `merge_asr_words` joins Whisper number
  pieces ("1" ",000", "$6" ".95"); units (42TB) and letter-digit tokens (B2).
- `inspector/align`: 2:1 / 1:2 compound and homophone matches; soft symbol tokens ("$" dollars) -> `formatting` notes;
  error kinds unchanged (substitution, missing, unexpected, repeated) + `asr_suspect` on low-probability insertions.
- Report `version` 2; take summaries carry `version` + `audio_sig`; `jobs.refresh_inspections` re-scores old results
  from `asr/*.asr.json` or clears them; reviews (`unit.review` = take id) exclude a unit from `flagged` but not from
  the error count; project threshold `max_errors` in takes.json.

## 5. Dependencies

**New environment `envs\app` (Python 3.12, uv, locked)** — locked in `engines/app/uv.lock`:

| Package | Purpose | Licence | Size |
|---|---|---|---|
| PySide6-Essentials 6.11.x | Qt Widgets UI | LGPL-3.0 [V] | ≈ 76 MB wheel [V] |
| sounddevice 0.5.x | playback, recording | MIT (bundles PortAudio, MIT) [E] | < 1 MB [E] |
| numpy | buffers, peaks | BSD-3 | ≈ 15 MB |
| soundfile | WAV/FLAC I/O | BSD-3 | ≈ 1 MB |
| psutil | CPU/RAM monitor | BSD-3 | < 1 MB |
| *dev:* pytest, pytest-qt | UI and acceptance tests | MIT | small |

- **No changes** to `envs\qwen3tts` or `envs\whisper`. The worker only uses the standard library plus what is
  already installed.
- **Existing system tools:** FFmpeg 9.1 (already installed). *Distribution note:* this winget "full" build is GPL;
  an installer should bundle an LGPL build [E].
- **Not needed for v0.1:** Rust, Node, QtMultimedia, pyqtgraph, pedalboard, PyInstaller (packaging comes later).
- **Icons:** an original Zero Voice SVG set, optionally based on Lucide (ISC) [E: verify licence text]; copied files,
  not a dependency.

## 6. Audacity interoperability

Facts [V, Phase 2 + Dec 2026 check]:
- Audacity 4.0 uses AUP4 and dropped mod-script-pipe and macros.
- Audacity 3.7.x keeps mod-script-pipe.
- AUP3 is an undocumented SQLite schema.
- The Audacity 4 Open dialog accepts `.aup4`, `.aup3` and audio files.
- `.lof` (list of files) import is documented for 3.x; it is not confirmed for Audacity 4 [V: manual pages; 4.x unconfirmed].

| Mechanism | Decision |
|---|---|
| **Lossless stem export** (v0.1) | One WAV per track (48 kHz, 32-bit float or 24-bit), all starting at t = 0 and the same length, so alignment needs no offsets. Also a full mix, `labels.txt` (Audacity label format: sentence start/end/text) and `project.lof`. |
| **Edit in Audacity** (v0.1) | Writes the stem package, then starts `audacity.exe` (path set in Settings) with the `.lof` file, or with the stems if `.lof` is unsupported. The user saves an AUP3/AUP4 project from Audacity. The round trip back is Import Audio. |
| Writing AUP3 directly | **Not supported** (undocumented schema, risk of corrupt projects). Rejected. |
| Audacity-generated AUP3 via mod-script-pipe (3.7 only) | Optional later: `Import2` for each stem, then `SaveProject2`. Needs the user to enable the module; brittle with modal dialogs. Deferred. |
| AUP4 | Deferred until the format is documented. |

Not yet tested with Audacity installed.

## 7. Future expansion (not v0.1)

- **v0.2 multi-track editing:**
  - Clip move, fades, mute/solo, gain/pan and a track mixer, using the same clip model and an offline mix renderer.
  - Snap, and a labels track.
- **v0.2 effects:**
  - Per-clip/track FFmpeg filter chains (EQ, compressor, de-esser, gate, noise reduction via `afftdn`/`arnndn`),
    rendered offline with a preview render.
  - Real-time effects only if needed later.
- **Later:**
  - A speaker-similarity score (model not chosen).
  - Talker CUDA graphs (non-exact; needs a listening review).
