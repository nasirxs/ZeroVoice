# Zero Voice — Getting Started (0.1.0)

Everything runs on this computer. Nothing is uploaded, and only voices with a consent record can be used.

## Start
Double-click the **Zero Voice** shortcut. The window appears at once, and the voice engine loads in the background (the
status bar shows the engine state, VRAM, CPU and RAM).

## Make a voice-over in six steps (Beginner mode)
View › Beginner Mode shows a step bar: **1 Voice → 2 Script → 3 Generate → 4 Review → 5 Master → 6 Export**.
The next step is in bold, with one sentence of help. Click a step to go to its controls.

1. **Voice** — choose your voice (✔ consent record on file).
2. **Script** — type or paste the text. Sentences are coloured once generated; a wavy underline means the text changed
   after generation.
3. **Generate** (Ctrl+G) — sentences appear on the timeline as soon as each one is spoken. Stop (Esc) finishes the
   current sentence; Stop now ends at once and restarts the engine (finished sentences are kept).
4. **Review** — Inspect All checks every sentence with speech recognition (transcription only: it does not judge accent
   or similarity). Click an error to jump to it (F8 = next). "Fix flagged sentences" makes new takes within the limits
   set in Voice Expert › Regeneration. Approved sentences are never changed.
5. **Master** — the style's preset sets loudness and polish (e.g. Podcast Pro: −16 LUFS stereo, true peak −1 dBTP).
6. **Export** — WAV, AIFF, FLAC, MP3, AAC, M4A, OGG Vorbis, Opus or WMA (see Export formats). Existing files are only replaced after you confirm, and voice samples or project
   files can never be overwritten.

## The workspace
- **Top bar:** file buttons · transport (⏮ start, ▶/⏸ play-pause, ■ stop, ● record, ⏭ end, loop) · large time
  display · stereo level meters (dBFS, peak-hold ticks; the red CLIP box latches at 0 dBFS — click it to reset) · edit
  and zoom buttons. Hover any button for its name and shortcut.
- **Production bar:** Generate · Stop · Inspect · Master · Export · Raw / Master (A/B at the same position, Ctrl+B).
- **Automatic workflow** (under the Generate button): *Master after generating* is on by default (style's mastering
  preset); tick *Inspect after generating* for Generate → Inspect → Master. The raw takes are never changed.
- **Script panel:** word count, sentence count and estimated duration (measured from your voice once something has
  been generated), sentence status legend, and a progress bar while generating.
- **Tracks:** each header has **M** (mute), **S** (solo), a gain bar (−24…+12 dB) and a pan bar — drag them,
  double-click to reset. Every change is one undo step and applies to playback, masters, exports and stems.
  Tracks › Add Track / Remove Track (the Voice and Recording tracks are fixed).
- **Zoom:** Ctrl+wheel = time, Ctrl+Shift+wheel or Ctrl+Shift+↑/↓ = track height. View › *Fit to Width After
  Generating* is on by default.
- **Panels:** drag the edges to resize. The three panel buttons at the right of the top bar (or Ctrl+Alt+1 /
  Ctrl+Alt+2 / Ctrl+J) show or hide the left, right and bottom panels. The bottom panel's **▾ Collapse** shrinks it to
  its tabs (click a tab or **▴ Expand** to restore); **Clear completed** is next to it. Sizes are remembered;
  View › Reset Workspace Layout restores the default.
- **Branding:** the official Zero Voice logo is used for the window, taskbar, desktop shortcut and About box (files in `src\zerovoice\app\assets\branding\`; see the README there).

## Voice Expert
Two kinds of controls, shown separately:
- **AI generation** (sent to the voice model; affects only new takes): temperature, top-k/p, repetition penalty,
  sub-talker texture, max length. At defaults the approved presets reproduce exactly.
- **Audio post-processing** (after generation; takes are never changed): speaking speed (pitch kept), pitch in
  semitones, output gain, silence trim, sentence pause and paragraph pause (blank line in the script).
  New generations use these settings automatically; **Apply to project** processes the current project (one undo
  step; the Voice track is laid out again). **A/B ⇄** switches the current sentence between original and processed.
  **Defaults** = nothing processed.
- **Voice preset:** 🔒 factory presets are protected. *Save as…* stores the exact style, voice, AI settings,
  post-processing and accent; *Save*, *Duplicate*, *Rename…*, *Delete* for your own presets (stored in
  `config\user_presets.json`). *Reset to original settings* = the approved configuration.
- **Sentence delivery** (select a sentence in the Takes tab): its own speed, pitch, gain and pause after, and AI
  temperature / top-p for its next takes. *Generate alternatives ×N* makes N new takes to compare (A/B at equal
  loudness in the Takes tab); the take in use only changes when you choose another.
- **Accent:** the original accent of your voice is the default and is always used for generation. *American* and *British*
  are **experimental**: VoiceDesign speaks the sentence with a native accent and OpenVoice converts it towards your
  voice (watermarked). They sound less like you, so they are only added as extra takes (e.g. `u01_us1`) — never
  selected automatically, never replacing a take. Compare and choose yourself.
- **Delivery hints** (under the script): punctuation advice — commas and full stops are phrase breaks, `?` lifts the
  ending, `!` adds energy, `…`/`—` hold a pause. Advice only; your script is never changed.
- No emotion sliders: the model has no emotion input.

## Voice profiles
- **＋** next to the voice list (or Generate › New Voice Profile…): name, speaker, relationship, consent statement
  and confirmation, then one or more recordings (30–60 s of clear speech is best, minimum 5 s). The originals are
  copied unchanged into `voice_samples\<speaker>\reference\`; a consent record is written first. Nothing is uploaded.
- **▶ Test** plays a test sentence with the chosen voice (saved under `output\voice_tests\`, not in the project).
- A voice without a consent record cannot be used.

## Export formats
The Export dialog shows only the options that apply to the chosen format; each format has a one-line note.

| Format | Sample rates | Options | Notes |
|---|---|---|---|
| WAV | 22.05–96 kHz | 16 / 24-bit, 32-bit float | Production master: 48 kHz / 24-bit |
| AIFF | 22.05–96 kHz | 16 / 24-bit | Uncompressed (Apple) |
| FLAC | 22.05–96 kHz | 16 / 24-bit, compression 0–12 | Lossless at every level |
| MP3 | 32 / 44.1 / 48 kHz | CBR 96–320 kbps or VBR V0–V6 | Choosing a VBR quality turns CBR off |
| AAC (.aac) | 32–96 kHz | 96–320 kbps | Raw stream; no title/artist tags |
| M4A | 32–96 kHz | 96–320 kbps AAC | Best for Apple devices and podcasts |
| OGG Vorbis | 22.05–48 kHz | quality q0–q10 or 96–320 kbps | Default q6 |
| Opus | 48 kHz only | 32–256 kbps (VBR) | Very efficient for speech |
| WMA | 32 / 44.1 / 48 kHz | 64–192 kbps (WMA 2) | For older Windows software |

Every export is a new file encoded from the 48 kHz / 24-bit master (or mix); title and artist are written where the
format supports tags. Existing files and protected folders are handled exactly as before.

## Quality Inspector and Regenerate Flagged
- Each issue has a type: **missing**, **extra word**, **repeated**, **substituted**, **possibly misheard** (an extra
  word the recogniser itself was unsure about — still counted; listen) and, for listening only, **low confidence** and
  **notes** (words that sound identical, e.g. they're/their, or number formatting such as "$1, $3, and $6").
- Click an issue: the panel shows the **expected** script and what was **heard**; **▶ Play sentence** plays it.
- **✓ Mark reviewed**: you listened and the take is correct. The sentence is no longer flagged for regeneration, but its
  errors stay in the count (the Inspector never shows zero for unresolved errors). The review belongs to that take
  only; undo with Ctrl+Z or **✗ Remove review**.
- Spoken numbers and money ("seven hundred and forty", "six dollars and ninety-five cents", "a thousand", "42TB") are
  compared with the recogniser's digits as equal. A standalone "And" is always checked.
- **Regenerate Flagged** inspects every new take and uses the best one (approved and reviewed sentences untouched;
  bounded by Regeneration limits). The Log reports which sentences were corrected and which are still flagged. If a
  master existed it is refreshed; A/B never plays an outdated master.
- **Script check:** text that looks damaged (two words joined like "everydaFirst", a sentence starting in lower case
  after a full stop, a lone letter) is named in Delivery Hints and the Inspector. Regenerating cannot fix the script —
  edit the text. The app never changes your script.
- Each sentence shows its last regeneration outcome: corrected, improved, or not corrected (with "same error in every
  take" when that happened). A warning appears if the timeline plays a different take than the one inspected.
- **Performance profiles:** a voice can have extra profiles for different deliveries, such as a hook or an outro. None
  are included. If you have some, choose one in *Performance* under VOICE and click *Sentences* (the sentences
  selected in the script, or the one at the cursor) or *All*. Only those sentences are rendered again with it; the rest
  stay as they are. Undo restores the previous profile. Voice Expert › *Section pause* adds a longer pause where the
  profile changes (e.g. hook → narration). Your default voice is never changed.
- **Edited sentences:** if you split or trimmed a sentence on the timeline, a new take is not swapped in (that would
  lose your edits). The Inspector keeps reporting the audio you hear and names the better take; to use it, undo the
  edits or delete the sentence's pieces and choose the take in Takes. Moved clips and clip gain are kept on swap.
- **Paste check:** pasting with the cursor inside a word shows a warning (your text is pasted exactly; Ctrl+Z undoes).
- Results from an older Inspector are re-checked automatically when a project opens (no model needed); a take whose
  audio changed shows as not inspected until Inspect All.

## Expert mode
- **Takes** (bottom): every sentence's alternatives. Play, A/B at equal loudness, Approve (locks), Reject, New take.
- **Voice Expert** (right): only settings the model really has (temperature, top-k/p, repetition penalty, sub-talker,
  max new tokens). Defaults reproduce the approved presets exactly.
- **Timeline**: click to seek, drag to select, Ctrl+wheel zoom. Cut/Copy/Paste, Split (Ctrl+I), Trim (Ctrl+T),
  Delete; every edit can be undone.
- **Record** (R): records onto the Recording track at the playhead. Choose the microphone in Audio › Audio Device.
- **Batch** (Generate › Batch Generate…): many .txt scripts, each becomes a project → inspected → fixed → mastered →
  exported to one folder.
- **Export Stems / Edit in Audacity**: one WAV per track plus sentence labels and an Audacity file list.

## Install, components and updates
Most people install from source (see the README). If you built **Zero Voice Setup** (`Setup.exe`, see `INSTALLER.md`),
choose Recommended, Minimal, Full or Custom; Setup checks this computer's hardware and shows which features are tested on it. Edit › Components & Updates… (or Preferences ›
Components) shows every component, adds missing ones, verifies or repairs files, removes optional parts, moves models
or environments to another drive, sets up FFmpeg and checks for validated updates (nothing installs without your
confirmation). The Start menu entry **Zero Voice Setup** also offers Modify, Repair and Uninstall. See `INSTALLER.md`.

## Projects
File › Save (Ctrl+S) writes ONE project file (`<name>.zvproj`); a new project asks for a name the first time. Imported
and recorded audio, takes and inspection results are stored inside it, so a project is self-contained and can be moved
to another computer. Older project folders still open (they are copied, never changed). Double-clicking a `.zvproj`
opens it. Open Recent lists your last projects; the app asks before closing unsaved work and offers to recover work
after a crash. Tools › Clean Up Cache and Renders frees disk space (recordings, takes, exports and the current master
are kept).

## Where things are
Installed copy: projects, recordings, voice library, exports and settings under `Documents\Zero Voice\` (or the folders
chosen in Setup); the application, its Python environments and models under `%LOCALAPPDATA%\Programs\Zero Voice`.
Source copy: everything is inside the cloned folder: `projects`, `voice_samples`, `config`, `output`, `models` and
`cache`, all ignored by Git. Nothing is shared, uploaded or committed to Git. Back up your data as described in `BACKUP_AND_RECOVERY.md`;
supported hardware is listed in `HARDWARE_COMPATIBILITY.md`, open issues in `KNOWN_ISSUES.md`.
