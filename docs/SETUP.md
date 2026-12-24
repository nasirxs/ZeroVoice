# Developer setup

Follow the installation steps in the [README](../README.md) first. This page covers how the setup works, testing and
building Setup.

## Folders

Everything stays inside the cloned folder. Git ignores all of these:

| Folder | Contents |
|---|---|
| `envs\app` | desktop interface and pytest |
| `envs\qwen3tts` | voice generation worker (PyTorch, CUDA 13) |
| `envs\whisper` | speech recognition (CTranslate2, CUDA 12) |
| `models\` | downloaded AI models |
| `cache\`, `tools\` | package caches, temporary files and the uv-managed Python |
| `voice_samples\`, `projects\`, `output\`, `config\` | your voices, projects, exports and settings |

The exact versions are locked in `engines\<name>\uv.lock`. Use `uv sync --frozen` so the lock is not changed. The three
environments are separate because their CUDA versions and package versions conflict.

`scripts\zv-env.ps1` points uv, Hugging Face and temporary files at this folder for the current PowerShell window. It
changes nothing system-wide.

## Troubleshooting

- **A large package download times out:** set `$env:UV_HTTP_TIMEOUT = 300` and run the command again.
- **A model download stops:** run the same command again. It resumes, and every file is checked against its SHA-256.
- **`SoX could not be found`:** harmless. It belongs to a tokenizer Zero Voice does not use.
- **`flash-attn is not installed`:** expected on Windows. PyTorch attention is used instead.
- **"Not installed: …" in the app:** the environment or model for that feature is missing.
- **Speed and pitch controls fail:** your FFmpeg build has no `rubberband` filter. Use a full build.

## Run the tests

Close Zero Voice first, then in a prepared PowerShell window:

```powershell
.\envs\app\Scripts\python.exe -I scripts\dev\run_suite.py                       # everything
.\envs\app\Scripts\python.exe -I scripts\dev\run_suite.py test_export test_cleanup   # matching files only
.\envs\app\Scripts\python.exe -I -m pytest tests\test_project_edit.py -q         # one file with pytest
```

`run_suite.py` runs each file in its own process and picks the right environment. Window tests open real windows for a
short time.

**Tests that need a reference voice.** Some end-to-end and GPU tests compare new audio with approved recordings of a
private voice, which is not published. They are skipped when that voice is missing. `test_public_workflow_gpu` covers the
whole workflow without it: it invents a synthetic voice, then clones, generates, checks, masters and exports. It needs
the Base, VoiceDesign and Whisper models.

## Build the Setup program (optional)

Building needs uv at `tools\uv\uv.exe`, the uv-managed CPython 3.12.16 in `tools\python`, all three environments and the
downloaded models (for the licence notices).

```powershell
.\envs\app\Scripts\python.exe -I -X utf8 scripts\dev\build_setup.py catalog   # model list and licence notices
.\envs\app\Scripts\python.exe -I -X utf8 scripts\dev\build_setup.py bundle    # build\dist\ZeroVoice-Setup
```

See [INSTALLER.md](INSTALLER.md) for the design and [LICENSING.md](LICENSING.md) before you publish a bundle.
