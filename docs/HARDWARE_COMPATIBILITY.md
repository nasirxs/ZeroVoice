# Zero Voice — Hardware Compatibility (0.1.0)

Only one computer has been tested. Everything else below is **not tested**: Zero Voice Setup labels such
configurations *experimental* or *unsupported* and never claims compatibility it has not seen.

## Tested (verified, 2026-12)

| Part | Reference machine |
|---|---|
| OS | Windows 11 Pro 64-bit, build 26300 |
| CPU | Intel Core i5-12600K (16 logical cores) |
| RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 3080, 10 GB |
| NVIDIA driver | 621.01 (CUDA 13.x runtime shipped inside the PyTorch wheels; no CUDA Toolkit installed) |
| Storage | NVMe SSD |

Measured on it: voice generation RTF 0.76 (optimised: 1 s of speech in 0.76 s) / RTF 1.99 (stock fallback); peak VRAM 4.5 GB during
generation, 5.8 GB peak in the full application including Whisper (models are never loaded together); app window
0.7–1.5 s, engine ready 1.0–1.8 s after start; app RAM about 140 MB, generation worker up to 1.9 GB.

| Feature | Requirement | Status |
|---|---|---|
| Application, recording, editing, mastering, export | Windows x64 | tested |
| Voice generation and cloning (Qwen3-TTS) | NVIDIA GPU | tested on RTX 3080 10 GB only |
| VoiceDesign, OpenVoice V2 accent takes | NVIDIA GPU | tested on RTX 3080 10 GB only |
| Transcription / Inspector (Faster Whisper) on GPU | NVIDIA GPU | tested on RTX 3080 |
| Transcription on CPU (int8) | any x64 CPU | tested on i5-12600K (RTF 1.36 on an 8 s clip; much slower than GPU) |

## Not tested

- Other NVIDIA GPUs: shown as *experimental* when VRAM ≥ 8 GB (estimate, not measured) and the driver is ≥ 580
  (the documented minimum for the CUDA 13 runtime; not tested below 621.01).
- GPUs with less than 8 GB VRAM, AMD and Intel GPUs, no GPU: voice generation **unsupported**; everything else works,
  transcription on the CPU.
- Windows 10: experimental (not tested). ARM64 Windows: unsupported.
- Laptops with hybrid graphics, multiple GPUs, display scaling above 100 % on a physical monitor (see
  KNOWN_ISSUES.md), less than 16 GB RAM.

## Drivers

Zero Voice never installs or replaces NVIDIA display drivers. If Setup reports an old driver, install the current
Game Ready or Studio driver from https://www.nvidia.com/Download/index.aspx and run Setup again.
