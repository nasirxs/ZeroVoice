# Dependency locks and component map

Exact pins from the working environments (`uv pip freeze`), for the Setup program. Nothing here is installed
automatically.

| File | Environment | Pins |
|---|---|---|
| `app.lock.txt` | `envs\app` (UI) | 16 (6 development-only: pytest, pytest-qt, iniconfig, pluggy, pygments, colorama) |
| `qwen3tts.lock.txt` | `envs\qwen3tts` (TTS worker) — as installed | 91 |
| `qwen3tts.no-gradio.txt` | the same without the qwen-tts demo web UI | 55 |
| `whisper.lock.txt` | `envs\whisper` | 29 |
| `*.licenses.txt` | size and licence of every installed package | — |

torch / torchaudio `+cu130` come from `https://download.pytorch.org/whl/cu130`; everything else from PyPI.
`qwen-tts` declares `gradio` as a requirement, so the no-gradio set must be installed with `--no-deps`.

## Verified combinations (tested on this machine)

| Component | Versions | Evidence |
|---|---|---|
| Python | 3.12.16 (uv-managed, `tools\python`) | all three envs |
| UI | PySide6-Essentials 6.11.3, numpy 2.5.5, soundfile 0.13.1, sounddevice 0.5.6 | test suites |
| TTS | torch 2.11.0+cu130 (CUDA 13.0, cuDNN 9.19), transformers 4.57.3, accelerate 1.12.0, qwen-tts 0.1.1, librosa 1.0.1 | generation tests |
| TTS without Gradio | same, 55 packages | bit-identical seeded generation |
| Whisper | faster-whisper 1.2.1, CTranslate2 4.9.2, nvidia-cublas-cu12 12.9.1.4, nvidia-cudnn-cu12 9.29.0.40 | GPU and CPU int8 |
| GPU / driver | RTX 3080 10 GB, driver 621.01 | — |
| FFmpeg | 9.1 full build (gyan.dev) | export and transcription tests |

## Component map (for the installer)

| Component | Requires | Environment / files | Size on disk | Category |
|---|---|---|---|---|
| Core | — | `tools\python`, `envs\app` (runtime pins only), `src`, FFmpeg | ~0.32 GB + FFmpeg | mandatory |
| GPU acceleration (NVIDIA) | Core, NVIDIA driver supporting CUDA 13 | torch cu130 wheel (inside the TTS env); CUDA 12 wheels (inside Whisper env) | included below | hardware-specific |
| Qwen3-TTS generation + cloning | Core, GPU acceleration | `envs\qwen3tts` (no-gradio set ~3.18 GB) + `models\Qwen3-TTS-12Hz-1.7B-Base` 4.23 GB | ~7.4 GB | optional (recommended) |
| VoiceDesign | Qwen3-TTS | `models\Qwen3-TTS-12Hz-1.7B-VoiceDesign` 4.21 GB | 4.21 GB | optional |
| OpenVoice V2 (accent takes) | Qwen3-TTS env | vendored code + `models\OpenVoiceV2` 0.12 GB + `models\WavMark` 0.01 GB | 0.13 GB | optional |
| Faster Whisper | Core (GPU optional: CPU int8 works) | `envs\whisper` 1.98 GB (CUDA 12 wheels 1.77 GB of it) + `models\faster-whisper-large-v3` 2.88 GB | ~4.9 GB | optional (recommended) |

Without the CUDA 12 wheels Faster Whisper runs on CPU only (not yet measured as a separate install).

## Never part of an installation package

`tests\`, `benchmarks\`, `scripts\dev\`, `scripts\download_model.py`, `cache\` (incl. `cache\uv`, `cache\tmp`),
`output\`, `projects\`, `voice_samples\`, `config\`, `.git\`, `.claude\`, `*.lock.txt` (input to the installer, not
payload), pytest / pytest-qt and their dependencies.
