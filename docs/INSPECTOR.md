# Voice Quality Inspector

Legend: **[V]** verified 2026-12-10 · **[M]** measured on this PC · **[E]** estimate/published figure.

## What it measures — and what it does not
| Measured (transcription agreement) | NOT measured |
|---|---|
| Word error rate vs script; missing, substituted, unexpected, repeated words; per-sentence status + timestamps; low ASR-confidence words (listening hints) | Pronunciation quality, accent, prosody/emotion, speaker similarity. A correctly transcribed word can still sound accented or wrong; ASR can mishear correct speech. Those remain listening decisions. |

The script is **not** passed to Whisper as a prompt, so transcripts reflect what is audible.

## Architecture (modular, UI-ready)
| Module | Env | Role |
|---|---|---|
| `zerovoice/text.py` | any | sentence splitter (moved from engine; engine re-exports, behaviour unchanged) |
| `inspector/textnorm.py` | any | identical normalisation of script + transcript (case, punctuation, contractions, numbers/years/decimals/%, UK→US spelling, curly quotes) |
| `inspector/align.py` | any | Levenshtein word alignment, WER = (S+D+I)/N, repeat detection |
| `inspector/report.py` | any | sentence report (status, WER, errors with timestamps, low-confidence hints) → `.inspect.json` + `.inspect.md` |
| `inspector/takes.py` | any | take store (`takes.json`): alternatives per unit, manual approve/reject, auto-select, bounded regeneration plan |
| `zerovoice/presets.py` | any (render: qwen) | read-only access to approved style presets + exact rendering (bit-exact verified) |
| `inspector/transcribe.py` | **whisper** | Faster Whisper wrapper: offline, GPU only, float16, word timestamps |
| `scripts/zv_inspect.py` | qwen3tts | CLI/orchestrator; Whisper runs as a separate process |

## Sequential model loading
Qwen generation (in-process) → `unload()` → Whisper subprocess (loads once per batch, exits → VRAM fully released) → next round. Never both on the GPU.

## Regeneration design
- Unit = sentence for per-sentence presets (Podcast Pro), whole clip for single-pass presets (Viral Hook).
- Attempt 0 = the approved preset rendering (seed rule base+i). Attempt k uses seed base+i+1000·k.
- Bounds: `--max-attempts` per unit (default 3), `--max-total` per round (default 8), `--max-errors` tolerance (default 0).
- **Approved units are locked**: never regenerated or auto-reselected. Auto-selection picks fewest errors → fewest low-confidence words → earliest attempt, among candidates only. Rejected takes are never selected.
- You can approve a take despite an ASR flag (e.g. a name Whisper mishears).
- `compare` writes loudness-matched (−16 LUFS) copies of every take of a unit for A/B; `assemble` joins selected takes with the preset pause and masters with the preset chain. Approved presets themselves are never modified (tests hash the preset file).

## CLI
```
envs\qwen3tts\Scripts\python.exe -I scripts\zv_inspect.py inspect AUDIO --script FILE
envs\qwen3tts\Scripts\python.exe -I scripts\zv_inspect.py new PROJECT --preset podcast_pro --script FILE
...regen PROJECT --max-attempts 3 | list | approve PROJECT UNIT TAKE | reject | unapprove | compare PROJECT UNIT | assemble PROJECT
```

## Faster Whisper environment [V]
`envs\whisper` (1.98 GB), locked in `engines\whisper\` (pyproject, uv.lock, requirements.lock.txt):
faster-whisper 1.2.1 (MIT) · ctranslate2 4.9.2 (MIT; CUDA 12 + cuDNN 9) · nvidia-cublas-cu12 12.9.1.4 and nvidia-cudnn-cu12 9.29.0.40 (official NVIDIA Windows wheels; NVIDIA proprietary runtime licences — review redistribution terms before commercial packaging) · onnxruntime 1.32 (MIT) · av 18.0.0 (BSD-3; pinned: PyAV 19 removed `av.open(metadata_errors=)`, which faster-whisper 1.2.1 uses) · tokenizers 0.23 (Apache-2.0).
DLLs are added per process (`os.add_dll_directory`); no PATH/system change. CTranslate2 sees the RTX 3080 with float16/bfloat16/int8 support [M]. No CUDA Toolkit needed.

## Model choice (approved and downloaded: large-v3)
| Model (CTranslate2) | Download [V] | Licence [V] | VRAM fp16 [E] | English accuracy |
|---|---|---|---|---|
| **Systran/faster-whisper-large-v3** @ edaa852e (recommended) | **2,948 MB** | MIT | ~3.5–4.7 GB (≈4.7 GB published for large-v2 beam 5) | highest of the family |
| faster-whisper-large-v3-turbo | 1,547 MB | MIT | ~2–2.5 GB | slightly lower (4-layer decoder) |
| faster-distil-whisper-large-v3 | 1,446 MB | MIT | ~2 GB | lower; English only |
| faster-whisper-medium.en | 1,460 MB | MIT | ~2 GB | lower |
Settings: float16, beam 5, best_of 5, temperature fallback, `condition_on_previous_text=False`, word timestamps, no VAD.
Upstream: OpenAI Whisper weights released under MIT (HF card of `openai/whisper-large-v3` lists Apache-2.0; both permissive).

## Tests
- `tests/test_inspector.py` (42 checks, no model): normalisation, alignment classes, synthetic timestamped report, take store rules (locks, bounds, seeds, reject), presets read-only. **Pass in both envs.**
- `tests/test_presets_render.py` (GPU): both approved presets re-rendered through `presets.py` are **bit-exact** to the approved takes. **Pass.**
- `tests/test_inspector_asr.py` (after model download): approved takes + existing clips, wrong-script detection, full project flow (new → check → bounded regen → approve → compare → assemble → inspect). **Pass (all checks)**, including forced regeneration (`--max-errors -1`) proving bounds and approved-unit locking.

## Measured results (2026-12-10) [M]
- Model: `models\faster-whisper-large-v3` @ edaa852e, 2.88 GB, SHA-256 verified, MIT.
- VRAM: ~4.0 GB above idle (nvidia-smi peak 4,935 MB vs 969 MB idle); fully released when the process exits. Load 3.0–5.2 s. RTF 0.36 on a 15.6 s clip, 0.07 on 56.5 s (first-call warm-up dominates short clips).
- Generated test clips: podcast preset WER 0.0 % (0/43 words), hook preset WER 0.0 % (0/36). Wrong-script control: 100 % WER (detected).
- Baseline on a real human recording: WER 2.2 % (3 of 134 words). These are either reading slips or ASR errors; the inspector cannot tell which. That is a practical floor for interpreting small WERs.
