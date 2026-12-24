# Changelog

## Unreleased

- Released as open source under the MIT License.
- Works from any folder: no path is tied to one computer any more.
- Added a README and a source installation guide; documentation moved to `docs/`.
- New end-to-end GPU test that uses a synthetic voice, so anyone can run it.
- Tests that need a private reference voice are skipped when it is not available.

## v0.1.0 (2026-12-16)

First complete version of Zero Voice: local, offline voice cloning and audio production on
Windows. Nothing is uploaded; no paid or cloud services.

### Voice
- Qwen3-TTS 1.7B voice cloning of consented voices only (consent record required per profile); Voice Profile
  Manager with favourites; portable `.zvprofile` import / export.
- Optimised inference path (about 1.3x faster than real time on the reference GPU), bit-identical to the stock path.
- Voice Expert: pacing, post-processing, alternatives, experimental accent takes (VoiceDesign + OpenVoice V2).
- Voice Quality Inspector (Faster Whisper large-v3) with per-sentence regeneration.

### Production
- Timeline editor with tracks, editing, undo / redo, playback and synchronized script highlighting.
- Recording studio (48 kHz / 24-bit originals never modified), offline noise reduction and cleanup.
- Mastering presets with loudness and true-peak targets; Final Voice Studio.
- Exports: WAV, FLAC, MP3, AAC / M4A, Ogg Vorbis, Opus, WMA; stems; subtitles (SRT / VTT); metadata; sections and
  YouTube chapters; Video Production Package.
- Speech-to-Text Studio (transcription and translation, GPU or CPU).
- Single-file `.zvproj` projects with crash recovery and Windows file association; batch generation.

### Installation
- Zero Voice Setup: Minimal / Recommended / Full / Custom, hardware detection, custom locations, offline installation,
  verified downloads, rollback, repair, uninstall keeping user data.
- Components & Updates: install / verify / repair / remove / move components, validated update combinations with
  staging and rollback, pinned FFmpeg download, configurable release feed.

### Fixed in the release candidate
- Reopening a saved `.zvproj` no longer discards inspection results.
- One version number everywhere: package, About dialog and Setup / Apps & features show 0.1.0 (were 0.0.1 and 0.6.0).
