# Zero Voice 0.1.0 — Known Issues and Limitations

Verified facts unless marked *estimate*.

## Affects daily use (minor)

| # | Issue | Impact / workaround |
|---|---|---|
| 1 | One-time UI pause while the main window is first shown: about 92 ms on a warm start, 187–253 ms on the first start of a new installation (cold disk cache). Located with `scripts/dev/stall_probe.py` at the first `show()`. | Once per launch, before any work; UI latency while working is 17–28 ms. Not changed (feature freeze; no audio impact). |
| 2 | After the voice model is unloaded (idle timeout or before Whisper) the worker keeps its CUDA context, about 0.8 GB VRAM, until it exits. | None in practice: measured peak 5.8 GB of 10 GB with Whisper running. |
| 3 | A Zero Voice worker appears as two `python.exe` processes in Task Manager. | Normal: the virtual-environment launcher starts the real interpreter. Both end with the app (no orphans in 10 launches / 15 restarts). |
| 4 | Projects saved before this release candidate reopen with their inspection results cleared if saved as `.zvproj` before the fix. | Run Inspect All once on such a project; files saved from v0.1 RC keep results. |
| 5 | CPU-only transcription is slow (RTF 1.36). | Use the GPU (default on the reference machine). |
| 6 | On the reference PC, Windows sometimes logged an NVIDIA driver error (`nvlddmkm`, event 153) during GPU work. Once, a test stopped responding at the same second. The cause is not known. | If generation stops responding, use **Stop now** or restart Zero Voice; finished takes are kept. |

## Not yet verified

These have not been tested. They are not known failures:

1. Urdu transcription and Urdu-to-English translation.
2. Long microphone recordings.
3. Pause / Resume and the clipping indicator with a real microphone (automated tests use a simulated device).
4. Windows display scaling of 125 % and 150 % on a physical monitor.
5. Import of a production package into a separate video-editing application.
6. Any computer other than the reference machine (HARDWARE_COMPATIBILITY.md).

## Installer and distribution limitations

| # | Limitation |
|---|---|
| P1 | A `Setup.exe` built from this repository is **not code-signed**, so Windows SmartScreen will warn. |
| P2 | Release feeds are **not authenticated**: files are checked against SHA-256 values that come from the feed itself, over HTTPS. No official feed exists, and none is configured. |
| P3 | Only one hardware configuration is tested (HARDWARE_COMPATIBILITY.md). Other NVIDIA GPUs are labelled experimental; VRAM minimum 8 GB is an *estimate*. |
| P4 | Shortcuts, file association and the Apps & features entry were validated with test names only, not on a clean Windows account. |
| P5 | The model download from Hugging Face has not been run end to end by Setup (12 GB; tests reused verified local copies). The downloader's resume / retry / checksum handling is tested locally and with the real pinned FFmpeg download. |
| P6 | Python package download sizes are not known before installation (installed sizes are shown). |
| P7 | Repair restores the installed version; newer application code arrives through a newer Setup run over the installation or a validated application update. |
| P8 | The Gradio-free TTS set passed all affected features but stays experimental in 0.1.0. |
| P9 | FFmpeg (GPL build, downloaded on request) and NVIDIA runtime wheels are not redistributed; distributors must keep it that way or review the licences again. |
