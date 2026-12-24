# Zero Voice — UI Design (v0.1)

Audacity-inspired layout (menu bar, toolbars, track timeline, selection bar) with an original Zero Voice identity.
Built with Qt Widgets docks, so users can rearrange panels and the layout persists.

## 1. Main window (Expert mode)

```
┌ Zero Voice — My Podcast.zvproj ─────────────────────────────────────────────────────────────────┐
│ File  Edit  View  Generate  Audio  Inspect  Tracks  Tools  Help                                 │
├─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ ▶ ⏸ ■ ⏮ ⏭ ● ⟲ │ ⌖ Select  ✂ ⧉ ⎘  ⊣⊢ Trim  ⟂ Split │ ↶ ↷ │ 🔍+ 🔍− ⤢ Fit │ ⚡ Generate │ L▕████▏ R▕███▏ │
├───────────────┬───────────────────────────────────────────────────────────────┬─────────────────┤
│ VOICE         │  0:00    0:05    0:10    0:15    0:20    0:25   (ruler)      │ [Expert|Inspect │
│ My voice     ▾│ ┌Voice ─────────────────────────────────────────────────────┐ │  |Master]       │
│ ✔ consent     │ │M S  ▁▃█▅▂ ▂▆█▃▁  ▃▇▅▂  ▁▄█▆▂▁  ▂▅▇▃   (sentence clips,  │ │                 │
│ Style:        │ │ gain │ [1 ✔][2 ✔][3 ⚠][4 ✔][5 ✔]      colour = status)    │ │ INSPECTOR       │
│ Podcast Pro ▾ │ └───────────────────────────────────────────────────────────┘ │ WER 2.3 % (1/43)│
│───────────────│ ┌Recording / Import ───────────────────────────────────────┐ │ ⚠ S3 0:07.2     │
│ SCRIPT        │ │M S  (empty — drop audio or press ● to record)            │ │  "habit"→"have" │
│ 1 Welcome ... │ └───────────────────────────────────────────────────────────┘ │ [Regenerate ⚠]  │
│ 2 Today, ...  │   ▲ playhead                                                   │ low-conf: 2     │
│ 3 ⚠ How do ...│                                                                │ Transcription   │
│ 4 I've tried..│                                                                │ only — not      │
│ 5 And honest..│                                                                │ accent/similar. │
│ [⚡ Generate]  │                                                                │                 │
├───────────────┴───────────────────────────────────────────────────────────────┴─────────────────┤
│ Selection  start 00:00:07.180  end 00:00:09.940  length 00:00:02.760   Rate 48000 Hz   Snap: off  │
├─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ [Queue | Takes | Log]  #12 Generate 5/5 ✔  #13 Inspect ⟳ 40 %  [Cancel]                         │
├─────────────────────────────────────────────────────────────────────────────────────────────────┤
│ Engine: Qwen loaded (fast) · VRAM 4.3/10 GB · GPU 46 % · CPU 12 % · RAM 1.9 GB · Offline ✔      │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Left dock, Voice & Script:**
  - Voice selector with consent badge, style preset selector, and the script editor.
  - The editor numbers each sentence and colours it by status: generated, approved, flagged or stale (text edited
    after generation).
- **Centre, Timeline:**
  - Ruler, tracks with mute/solo/gain, clips per sentence, and the playhead.
  - Click to seek; drag to select; Ctrl+wheel to zoom; Shift+wheel to scroll.
  - Double-clicking a clip selects it; double-clicking a sentence in the script jumps to its clip.
- **Right dock tabs:**
  - Voice Expert
  - Quality Inspector: clicking an error seeks to its timestamp and selects the sentence.
  - Mastering: preset, target LUFS/true peak, before/after report.
- **Bottom dock tabs:**
  - Job Queue (progress, cancel, retry)
  - Takes: per-sentence alternatives with A/B play (loudness-matched), approve/reject and lock icon
  - Log
- **Status bar:** engine state (Idle / Loading / Qwen loaded fast|stock / Whisper running), VRAM, GPU, CPU, RAM and
  an offline indicator.

## 2. Menus (v0.1)

| Menu | Items |
|---|---|
| File | New Project, Open, Open Recent, Save, Save As, Import Audio…, Export Audio…, Export Stems…, Edit in Audacity…, Close Project, Exit |
| Edit | Undo, Redo, Cut, Copy, Paste, Delete, Split, Trim to Selection, Select All, Select None, Preferences… |
| View | Zoom In/Out/Fit/Selection, Beginner/Expert mode, Theme (Dark/Light), Show panels ▸, Reset Layout |
| Generate | Generate All, Generate Selected Sentences, Regenerate Flagged, New Take for Sentence, Stop |
| Audio | Play/Pause (Space), Stop, Record (R), Loop selection (L), Audio Device… |
| Inspect | Inspect All, Inspect Selection, Next Issue (F8), Previous Issue |
| Tracks | Add Track, Remove Track, Mute/Solo, Track Gain |
| Tools | Master…, Engine Status, Unload Models, Restart Engine, Use Stock Engine (fallback) |
| Help | Getting Started, Keyboard Shortcuts, Licences, About |

Shortcuts follow Audacity where they exist: Space play/stop, Ctrl+X/C/V, Ctrl+I split, Ctrl+T trim, Ctrl+Z/Y, Ctrl+1/3
zoom, Ctrl+F fit.

## 3. Beginner mode

The same window with the Voice Expert tab, Tracks menu, takes A/B and advanced edit tools hidden. A step bar replaces
the toolbar's right side: **1 Voice → 2 Script → 3 Generate → 4 Review → 5 Master → 6 Export**.
- Each step enables its own controls and shows one sentence of help.
- At Review, the user sees the Inspector summary and a "Fix flagged sentences" button that runs bounded regeneration.
- Switching modes never changes the project.

## 4. Voice Expert (only genuinely supported settings)

| Group | Control | Backing [V] |
|---|---|---|
| Style | Style preset (Podcast Pro, Viral Hook, Plain) | `factory_presets.json` (read-only) |
| Delivery | Paced per sentence / single pass; sentence pause (s); silence trim on/off | `presets.py` |
| Takes | Seed, New take (next seed by the regeneration rule), alternate seeds | `sentence_seed` |
| Sampling | temperature, top_k, top_p, repetition_penalty | `Qwen3TTSEngine.generate` |
| Sub-talker | subtalker temperature/top_k/top_p, sampling on/off | same |
| Limits | max_new_tokens (truncation warning shown) | same |
| Language | English (default); other model languages are listed as "untested with this voice" | model config |
| Engine | Optimised (default) / Stock fallback | `fast`, `ZV_ENGINE_STOCK` |
| Regeneration | max attempts per sentence, max total per round, error threshold | `TakeStore.plan_regeneration` |

- Each control has **Reset to preset**. Changing any setting marks affected sentences as "settings differ" and never
  touches approved takes.
- **Not offered, because the Base model has no such control:** emotion, pitch, speaking-rate sliders, accent slider.
  Accent conversion (OpenVoice US/UK) and VoiceDesign arrive in v0.2 as separate "Alternative pipeline" options.

## 5. Dialogs

- **Export Audio:**
  - Format WAV (24-bit / 32-bit float), FLAC (24-bit) or MP3 (CBR 320 / VBR V0).
  - Sample rate 48 kHz by default. Channels mono or stereo.
  - Range: whole project / selection. Source: mastered or unmastered mix. File name pattern, metadata title/artist.
  - Shows the expected loudness. MP3 export is always made from a 48 kHz/24-bit render; the master is never
    overwritten.
- **Export Stems / Edit in Audacity:** destination folder, bit depth, include labels, open Audacity after export (path
  check in Settings).
- **Settings:**
  - Theme, mode, audio device, buffer size.
  - Projects folder, Audacity path, FFmpeg path (auto-detected).
  - Engine idle-unload minutes, stock fallback.
  - Regeneration defaults, consent enforcement (always on; display only).
- **New Project:** name, voice, style preset, optional script import (.txt).

## 6. Visual identity

- **Name and mark:** "ZERO VOICE" wordmark; logo is a circle "0" split by a waveform line. The design is original, with
  no Audacity artwork or colours.
- **Dark theme (default):**

  | Role | Colour |
  |---|---|
  | Window | #16181D |
  | Panels | #1F232A |
  | Raised | #272C35 |
  | Text | #E6E8EB, secondary #9AA3AE |
  | Accent (Zero teal) | #2EC4B6 |
  | Waveform | #3DD6C8 on #12151A |
  | Selection | rgba(46,196,182,0.22) |
  | Playhead | #FFB020 |
  | Approved | #4CC38A |
  | Flagged | #F5A524 |
  | Error | #F2555A |
- **Light theme:** window #F4F5F7, panels #FFFFFF, text #1B1F24, accent #128C82, waveform #0F8F85.
  Status colours are the same, with a ≥ 4.5:1 contrast check.
- **Typography:** Segoe UI 9.5 pt for the UI; time readouts use Cascadia Mono / Consolas.
- **Icons:** one consistent 20 px line-icon set (original SVGs; Lucide ISC as base if its licence is confirmed).
- **Accessibility:** every control is keyboard reachable, has a tooltip with its shortcut, and does not rely on colour
  alone; status also uses ✔ ⚠ ✖ icons.

## 7. Responsiveness rules

- The UI thread never waits on the worker, disk renders or FFmpeg. Long actions appear in the Job Queue with a Cancel
  button.
- Waveform peaks are computed in the background; a placeholder (flat line + "analysing") shows until they are ready.
- Generated sentences appear on the timeline as they finish, so playback can start while later sentences render.
