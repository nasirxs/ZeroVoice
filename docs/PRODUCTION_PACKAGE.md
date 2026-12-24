# Zero Voice Video Production Package — integration schema (v1)

A package is a plain folder or a ZIP of that folder. It can be read with any JSON parser and a WAV reader;
Zero Voice does not need to be installed. All timing in every file refers to the one WAV in `audio/`.

## Layout

| Path | Role (`files[].role`) | Content |
|---|---|---|
| `manifest.json` | — | this schema (read it first) |
| `audio/<name>.wav` | `narration` | final narration, 48 kHz PCM WAV, 24-bit (default) or 16-bit, mono or stereo |
| `subtitles/<name>.srt` | `subtitles_srt` | SubRip captions |
| `subtitles/<name>.vtt` | `subtitles_vtt` | WebVTT captions |
| `text/<name>.txt` | `transcript` | complete narration text |
| `text/<name>.chapters.txt` | `chapters` | YouTube chapter lines (`0:00 Title`) |
| `text/<name>.csv` | `sentences` | sentence-level rows with sample positions |
| `data/<name>.json` | `timeline` | `zerovoice.timeline-metadata` v1 (see `METADATA_SCHEMA.md`) |
| `data/<name>.sections.json` | `sections` | `zerovoice.sections` v1: section timing + chapters |
| `report/<name>.report.json` / `.md` | `report` / `report_text` | audio quality and inspection report |

Supplementary files are optional (chosen at export); `manifest.json` and the WAV are always present. `<name>` is the
user's file name (spaces and Unicode allowed). Paths in the manifest are relative, with `/` separators.

## `manifest.json`

```json
{
  "schema": "zerovoice.production-package", "version": 1,
  "created": "2026-12-15T12:00:00", "app": "Zero Voice", "name": "Test 2",
  "production_id": null,            // optional, the user's own text
  "production_key": "Test_2",       // always present, [A-Za-z0-9_.-]: use this for automation
  "kind": "long",                   // "long" (long-form video) or "short"
  "audio": {"file": "audio/Test 2.wav", "format": "wav", "codec": "pcm_s24le", "sample_rate": 48000,
            "bit_depth": 24, "channels": 2, "frames": 3779892, "duration_s": 78.74775, "sha256": "…",
            "source": "mix",        // "mix" (unmastered) or "mastered"
            "mastering_preset": null, "processing": "copied (already compliant, not reprocessed)"},
  "quality": {"integrated_lufs": -23.3, "true_peak_dbtp": -3.9},
  "positions_rate": 48000,          // every sample position in the package is at this rate
  "sections": {"count": 3, "chapters": 3},
  "subtitles": {"cues": 22, "segments": 3, "with_text": 3, "ratio": 1.0, "cue_timing": {"verified": 22}},
  "inspection": {"status": "unavailable", "unresolved_errors": [], "stale": []},
  "warnings": [],
  "files": [{"path": "audio/Test 2.wav", "role": "narration", "bytes": 22679396, "sha256": "…"}, …]
}
```

- `frames` = samples per channel; `duration_s` = `frames / sample_rate`.
- `subtitles.ratio` = share of audio parts with known text. `cue_timing`: `verified` (measured words),
  `derived`, `estimated` (proportional inside a measured span). Word timestamps are never invented.
- `inspection.status`: `ok`, `warnings` (issues or stale data), `errors` (unresolved speech errors in the listed
  segments) or `unavailable` (no speech inspection exists, e.g. imported audio).
- `warnings`: human-readable notes (missing text, stale sections, chapters, true peak, Shorts length).

## `data/<name>.sections.json`

`{"schema": "zerovoice.sections", "version": 1, "positions_rate": 48000, "audio_sha256": "…",
"sections": [{"id": "SEC001", "title": "…", "start": 0, "end": 1088366, "start_s": 0.0, "end_s": 22.674, "chapter":
true, …}], "chapters": [{"time": "0:00", "title": "…", "start": 0, …}]}` — `start`/`end` are sample positions in the WAV.

## Reading a package (any language)

1. Parse `manifest.json`; check `schema == "zerovoice.production-package"` and `version == 1`.
2. For each `files[]` entry: the file exists, its size equals `bytes`, its SHA-256 equals `sha256`.
3. Open `audio.file`; its sample count, rate and channels equal the manifest.
4. Use `production_key` as the identifier; times = sample positions / `positions_rate`.

Zero Voice validates exactly these points before it reports success, and writes the package through a staging folder
(an existing package is replaced only after the new one validated). Packages never contain voice references,
speaker embeddings, models or other project assets.
