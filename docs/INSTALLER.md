# Zero Voice Setup — installation architecture

Zero Voice Setup is an optional Windows installer you can build from this repository. No prebuilt, signed Setup is
published yet; most people should install from source (see the README). It was validated in separate folders on one PC.

## Pieces

| Piece | File | Role |
|---|---|---|
| Layout | `src/zerovoice/paths.py` | One place for every folder. No layout file → everything inside the repository folder (source checkout). Installed copy → `zerovoice.layout.json` next to `src\`. |
| Component service | `src/zerovoice/components.py` | Catalog (purpose, requirements, features lost without it, lock file, models, sizes), dependency resolution, availability, job → component map. Shared with the app, the worker and Components & Updates. |
| Model manifest | `src/zerovoice/install/models.json` | Every model file with size + SHA-256 at a pinned Hugging Face commit (generated from the verified `ZV_PROVENANCE.json`). |
| Hardware | `install/hardware.py` | Windows, architecture, CPU, RAM, NVIDIA GPUs (name, VRAM, driver), other GPUs, FFmpeg; tested / experimental / unsupported per component. |
| Downloader | `install/downloader.py` | HTTPS only, resume (`Range`), retry with backoff, cancel, size + SHA-256 before use, atomic rename; hard-link reuse of verified local copies. |
| Engine | `install/engine.py` | Preflight, journaled install with rollback, validation, repair, modify, uninstall. |
| Wizard | `install/wizard.py` | Welcome · System · Components · Locations · Install · Validation · Finish; Modify / Repair / Uninstall from the installed copy. |
| Entry point | `scripts/zv_setup.pyw` | GUI by default; `--silent` runs the same engine and writes a JSON report. |
| Bundle | `scripts/dev/build_setup.py` | `catalog` (models.json, runtime lock, notices) and `bundle` (`build\dist\ZeroVoice-Setup\`). |

## Setup bundle (`build\dist\ZeroVoice-Setup\`, 294 MB)

`Setup.exe` (C# launcher compiled with the .NET Framework compiler built into Windows; official icon; runs as the
user, no administrator rights) → `payload\runtime\python\pythonw.exe` → `payload\app\scripts\zv_setup.pyw`.

- `payload\app` — git-tracked application files minus development files (tests, benchmarks, `scripts\dev`,
  developer CLIs and docs) + `payload_manifest.json` (SHA-256 of every file) + lock files + `THIRD_PARTY_NOTICES.txt`.
- `payload\runtime\python` — the uv-managed CPython 3.12.16 (PSF licence); `payload\runtime\uv\uv.exe` (MIT/Apache).
- `payload\setup-site` — PySide6-Essentials + shiboken6 so the wizard runs before any environment exists (LGPL:
  separate, replaceable DLLs).
- Never in the bundle (checked by the build and by `test_installer`): models, environments, NVIDIA libraries,
  FFmpeg, voice samples, recordings, embeddings, profiles, projects, settings, caches.

## Components

| Id | Contents | Requires | Without it |
|---|---|---|---|
| core (mandatory) | app files, private Python, `envs\app` (`deps\app.runtime.lock.txt`, no pytest) | — | — |
| gpu | CUDA runtime libraries inside the AI environments (torch cu130 wheel; `nvidia-cublas/cudnn-cu12` for Whisper) | NVIDIA driver | generation unavailable; transcription on CPU |
| tts | `envs\qwen3tts` (`deps\qwen3tts.lock.txt`, full set) + Qwen3-TTS Base | core, gpu | Generate / Regenerate / voice creation / batch |
| whisper | `envs\whisper` (+ CUDA 12 wheels only with gpu) + faster-whisper-large-v3 | core | Speech to Text / Inspect / audio-timed subtitles |
| voicedesign (optional) | Qwen3-TTS VoiceDesign | tts | designed-voice accent takes |
| openvoice (optional) | OpenVoice V2 + WavMark (code vendored) | tts | conversion accent takes |

Modes: Minimal = core; Recommended = core + what the hardware supports (gpu, tts, whisper); Full = every supported
component; Custom = any selection, requirements added and dependents removed automatically. Unsupported components
cannot be selected.

The Gradio-free set (`deps\qwen3tts.no-gradio.txt`) is wired as `Options.lean_tts` but **off**. It passed every affected
feature in testing and stays experimental in 0.1.0.

## Compatibility rules (`hardware.assess`)

- Tested: Windows 11 x64; RTX 3080 10 GB with driver ≥ 621.01; Faster Whisper on CPU (int8).
- Experimental: other NVIDIA GPUs with ≥ 8 GB VRAM (estimate) and a driver ≥ 580 (CUDA 13, documented minimum, not
  tested); Windows 10 x64.
- Unsupported: no NVIDIA GPU, AMD / Intel GPUs, drivers below the minimum (the reason includes the NVIDIA driver
  page; Setup never installs or replaces display drivers), less than 8 GB VRAM, CPU voice generation, non-x64.
- No full CUDA Toolkit is ever installed: only the runtime wheels each selected component pins.

## Install transaction

Preflight (paths: absolute, allowed characters, no trailing dot/space, length; write permission; free space per
drive; existing non-Setup folders and environments refused; FFmpeg found or warned; hardware status) →
app files → runtime → one environment per component (`uv venv` + `uv pip sync` of the pinned lock, offline from a
package folder or online from PyPI / download.pytorch.org; import probe) → models (verified reuse → hard link /
copy, else pinned download; partial downloads kept in `<cache>\downloads` for resume) → user folders + layout file
→ shortcuts (Start menu + desktop), `.zvproj` association (HKCU), Apps & features entry → state file → validation
(import probes + the installed app started exactly like the shortcut with a PATH that has no developer tools).
Any failure or Cancel undoes the journal in reverse: only what this run created is removed.

## Maintenance

- Repair: verifies app files (manifest), environments (import probe) and model files (size + SHA-256); restores
  app files from the Setup payload, re-syncs broken environments, re-fetches damaged model files.
- Modify: installs added components, removes deselected ones (environment + models Setup placed).
- Uninstall: removes app, environments, Setup-placed models, shortcuts, association (only if still ours) and the
  Apps & features entry. Projects, recordings, voice library, exports, settings and crash-recovery copies are always
  kept; "remove downloaded packages" only clears package / temporary caches.

## In the app

The worker runs in `envs\qwen3tts` when voice generation is installed, otherwise in the core environment (audio jobs
and transcription still work). A job whose component is missing fails with "Not installed: … Add it in Settings > Components &
Updates (or Zero Voice Setup > Modify)"; the startup log lists missing components.

## Licensing

`THIRD_PARTY_NOTICES.txt` (generated) holds the licence text of every installed Python package, CPython, uv,
model licences (Apache-2.0 / MIT) and the vendored OpenVoice notice. NVIDIA libraries (proprietary), PyTorch CUDA
wheels and models are downloaded by the user's Setup from their official sources, not redistributed. FFmpeg (GPL
full build) is not bundled: Setup uses an installed FFmpeg or asks for its folder.

## Components & Updates

`Edit > Components & Updates…` (also a button in Preferences) is `app/components_dialog.py`, a front end for the
shared service `install/updates.py` + `engine.modify/repair/verify_install`. A copy not made by Setup (the development
checkout) is shown read-only.

| Shown per component | Source |
|---|---|
| purpose, lost features, needs / needed by | `components.COMPONENTS` |
| installed version | package metadata read from the component's environment; model revision from `ZV_SOURCE.json` |
| Zero Voice tested | the validated combination (`deps/combos.json`) |
| upstream (not tested) | PyPI JSON API / Hugging Face API, on "Check for Updates" only; information, never installed |
| hardware | `hardware.assess` (re-run before any acceleration install or update) |
| download / installed size | model manifest bytes (models) / measured installed size |
| location | the installation's layout |

Actions: install a missing component (resolves dependencies, reuses verified files and the package cache, offline
supported), verify (full SHA-256), repair, remove (with its dependents; user data never touched), move all models or
all environments to another folder (each item checked after the move, everything moved back on failure, restart
required), FFmpeg download / use an existing folder. The engine worker is stopped while its files change and
restarted afterwards.

**Updates.** Only validated combinations are offered: `deps/combos.json` (shipped) plus combos, model revisions and
application versions from a configured release feed. Channels: *stable* and *experimental* (experimental entries carry
warnings, e.g. the Gradio-free TTS set `tts-2026.12-lean`, still optional). Each update is confirmed by the user and
shows its changelog, validation note and warnings. Notification (off by default) only logs that updates exist.

| Kind | Staging and activation | Rollback |
|---|---|---|
| dependency | new environment `<env>.staged` from the combination's pins (uv, online or offline) → import check → swap, old kept as `<env>.rollback` → re-check | swap back; staging failure never touches the active environment |
| model | `<model>.staged`: unchanged files hard-linked (new directory entries), changed files downloaded and SHA-256 verified → swap | swap back. Files are never written in place, so hard-linked copies elsewhere stay intact |
| application | verified package (feed folder or HTTPS) extracted to `.update-staged`, every file checked against its manifest → replaced files backed up → start test of the updated app | backed-up files restored, added files removed |

Repair and Modify keep an activated combination (`pins` in `zerovoice.install.json`) and model revision
(`model_overrides`). Free space is checked first; interrupted downloads resume; cancel leaves the active version.
Requests carry only public package / model names and a generic User-Agent.

**Release feed.** No official Zero Voice distribution server exists yet, so none is invented: `install/release_sources.json`
ships empty and each installation sets its feed (HTTPS address or local folder for offline distribution) in the dialog.
Format `zerovoice.release-feed/1`:

```json
{"schema": "zerovoice.release-feed/1",
 "app": {"version": "0.7.0", "channel": "stable", "url": "ZeroVoice-0.7.0.zip", "size": 0, "sha256": "…",
         "changelog": "…", "validated": "…", "warnings": []},
 "combos": [{"id": "tts-2027.01", "component": "tts", "channel": "stable", "pins": ["torch==…"], "validated": "…"}],
 "models": {"Qwen3-TTS-12Hz-1.7B-Base": {"repo": "Qwen/…", "revision": "<commit>", "channel": "stable",
            "files": {"model.safetensors": {"size": 0, "sha256": "…"}}, "validated": "…"}}}
```

The application package is a zip of the payload files plus `payload_manifest.json` (as built by `build_setup.py`).

**FFmpeg** (`install/ffmpeg.py`): pinned FFmpeg 9.1 (n9.1-34-g0cad0744d7) win64 GPL shared build from BtbN
FFmpeg-Builds (linked from ffmpeg.org), 88 MB, SHA-256 from the GitHub release digest, downloaded on request only,
extracted through a staging folder (unsafe archive paths refused). GPL build because speed / pitch need librubberband;
Zero Voice runs ffmpeg.exe as a separate program and does not redistribute it; the licence comes inside the archive.
Any FFmpeg (existing ones included) must pass a functional check: 9 encoders (PCM, FLAC, MP3, AAC, Vorbis, Opus, WMA)
and 15 audio filters on a test tone; missing ones are listed with the features they affect.

**Public presets.** `factory_presets.json` (Podcast Pro, Viral Hook) carries the same delivery and mastering settings
without any voice: they apply to the user's own selected voice. An optional personal
`src/zerovoice/style_presets.json` replaces them when present; it is ignored by Git and never bundled.

## Validation

Minimal through `Setup.exe --silent`, Full (standard and Gradio-free), Custom online, restore from a backup and the
component manager were validated in isolated installations. Open items are in KNOWN_ISSUES.md. After a build,
`scripts/dev/release_checksums.py` records the bundle's checksums and `--verify` checks them.

## Open / later

Signed Setup.exe and update packages; Python-package download sizes before resolution (uv); an official release feed
once a distribution source exists.
