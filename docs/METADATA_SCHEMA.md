# Zero Voice timeline metadata — `zerovoice.timeline-metadata` v1

Written by `src/zerovoice/metadata.py` next to an exported audio file as `<name>.json` (plus optional `.srt`,
`.vtt`, `.csv`, `.txt`). **The exported audio is the source of truth**: every position describes that file.
Consumers must check `audio.sha256` (and `frames`) against the audio they use; a mismatch means the metadata
belongs to another export. File names are relative (no absolute paths); no voice references, recordings used for
cloning or speaker embeddings are referenced.

## Units
All positions are **integer sample frames of the exported file** (`timeline.positions_rate` = the export sample
rate), relative to its first sample. `*_s` fields are the same positions in seconds. `timeline_*_48k` and
`source_*_48k` keep the 48 kHz timeline / source positions for traceability.

## Status values (on `timing_status`, `text_status`, `word_status`, subtitle cue `timing`)
| value | meaning |
|---|---|
| `verified` | measured on the audio that plays (timeline sample positions at 48 kHz; Whisper words of the played file or of the final export; script text confirmed by the inspector for an untrimmed clip) |
| `derived` | computed from verified data (rate conversion ±1 sample; text of a trimmed clip from its own measured words; inspection made before timing-neutral processing — Final Studio / cleanup) |
| `unverified` | not confirmed (never inspected, or unresolved transcription differences) |
| `unavailable` | no reliable data — the field is empty, never invented |
| `estimated` | subtitle cues only: a long text without measured words split across its clip, times proportional to characters |

## Top level
`schema`, `version` (1), `generated`, `app`, `production_id` (optional, the user's own text, e.g. `VIDEO_003_S01`),
`production_key` (always present, machine-readable `A-Z a-z 0-9 _ . -`: the production ID if already safe, else
derived from it or from the project name), `project`,
`audio` {`file`, `sha256`, `sample_rate`, `channels`, `frames`, `duration_s`, `format`, `source` mastered|mix} — `null`
for timeline-only metadata (no export),
`timeline` {`sample_rate` 48000, `range_48k` [a, b], `frames_48k`, `positions_unit` "samples", `positions_rate`},
`script` {`text`, `sentence_unit`}, `voice` {`profile`, `preset`},
`segments` [...], `sentences` [...], `sections` [...], `chapters` [...], `gaps` [...], `silences` [...],
`final_transcription` bool,
`excluded` {`muted_or_not_soloed_tracks`}, `warnings` [str], `subtitles` {settings, `cues`, `estimated_cues`},
`status_legend`.

## `segments[]` — one per audible clip (mute / solo and the export range applied), in final time order
`order`, `id` (`seg0001`…), `kind` narration|recording|import, `track`, `clip_id`, `label`, `start`, `end`, `start_s`,
`end_s`, `duration_s` (exact clip positions), `speech_start`, `speech_end` (first / last measured word; `null`
without words — speech timing is never derived from clip edges), `section`, `section_title`, `timeline_start_48k`, `timeline_end_48k`, `source_in_48k`, `source_out_48k`, `timing_status`,
`coverage` full|partial|n/a (partial = trimmed, split or cut by the export range), `processed` (Final Studio copy),
`cleaned` (6N-B cleanup), `gain`, `sentence_id` (`S001`…), `take`, `voice`, `text`, `text_status`, `script_text`,
`script_text_audible` (true only for an untrimmed narration clip), `inspection` {errors, wer, low_confidence,
detail}, `issues` [str], `words` [{`word`, `start`, `end`, `probability`}], `word_status`, `overlaps` [segment ids].

## `sentences[]` — the script's sentences
`id`, `index`, `text`, `selected_take`, `approved_take`, `on_timeline`, `segments` [ids], `start`, `end`, `status`
("audible" | "not in the exported audio").

## `sections[]` / `chapters[]` (full videos assembled from parts)
`sections`: {`id` (`SEC001`…), `title`, `chapter`, `chapter_title`, `origin` {`name`, `file`, `sha256`}, `start`, `end`,
`start_s`, `end_s`, `segments`} in final order. Sentence ids inside a section are `SEC001.S001`….
`chapters`: only sections marked as chapters (never every sentence): {`start`, `start_s`, `timestamp` (`M:SS`, or
`H:MM:SS` for videos of an hour or more), `title`, `section`, `duration_s`}. The first chapter is listed at 0:00
(YouTube rule) with a warning if its section starts later; warnings flag < 3 chapters, chapters < 10 s and equal
timestamps. `<name>.chapters.txt` holds `timestamp title` lines ready for the YouTube description.

## `gaps[]` / `silences[]`
`gaps`: stretches with no audible clip (exact, from the timeline). `silences`: measured in the exported file (all
channels below −50 dBFS for ≥ 0.25 s, 10 ms resolution). Both {`start`, `end`, `duration_s`}.

## Other formats
- **SRT / WebVTT**: readable cues (configurable characters per line, lines, longest cue). Word-timed cues where words
  were measured; otherwise one cue per clip; `estimated` cues are counted in the JSON. WebVTT cue ids = segment ids.
- **CSV** (UTF-8 with BOM): one row per segment — the columns of `metadata.CSV_COLS`.
- **TXT**: the audible narration text in order (segments whose text is unavailable are left out).

Versioning: new optional fields keep v1; any change of meaning increments `version`.
