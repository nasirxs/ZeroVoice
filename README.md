# Zero Voice

**Local AI voice-over studio for Windows.** Write a script, generate narration in your own cloned voice, check it with
speech recognition, edit it on a timeline, master it and export it. Everything runs on your own computer.

![Zero Voice main window with sample content](docs/images/main-window.png)

- **Private:** scripts, recordings and voices are never uploaded. There are no accounts, API keys or telemetry.
- **Consent first:** a voice can only be used when its folder holds a consent record.
- **Free software:** the Zero Voice code is MIT licensed.

> **Status: 0.1.0, early release.** It has been tested on one computer (Windows 11, RTX 3080 10 GB). See
> [Known issues](docs/KNOWN_ISSUES.md) and [Hardware compatibility](docs/HARDWARE_COMPATIBILITY.md).

## Features

**Voice generation**
- Voice cloning with [Qwen3-TTS 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) from a short recording
- Sentence-by-sentence generation with alternative takes, A/B comparison and approval
- Repeatable results: the same text, voice and seed give the same audio
- Speed, pitch, pauses and per-sentence delivery controls
- Experimental American and British accent takes (Qwen3-TTS VoiceDesign + OpenVoice V2)

**Quality checking**
- Compares each sentence with the script using Faster Whisper and lists missing, extra, repeated or wrong words
- Regenerates only the flagged sentences, within limits you set

**Editing and recording**
- Non-destructive multitrack timeline with undo and redo, split, trim, gain, pan, mute and solo
- Microphone recording, noise reduction and audio cleanup that always work on a copy

**Mastering and export**
- Loudness and true-peak mastering presets for podcasts, studio voice, YouTube and short hooks
- WAV, AIFF, FLAC, MP3, AAC, M4A, OGG Vorbis, Opus and WMA
- SRT and VTT subtitles, chapters, timing metadata, stems, and a complete package for video editors

**Workflow**
- Speech-to-text studio with transcription and translation
- Batch generation, single-file `.zvproj` projects and crash recovery

## Requirements

| | Needed for voice generation | Without it |
|---|---|---|
| OS | Windows 11 x64 (Windows 10 is untested) | – |
| GPU | NVIDIA with 8 GB VRAM or more (tested on 10 GB; 8 GB is an estimate) | Recording, editing, mastering and export still work; transcription runs on the CPU |
| NVIDIA driver | 580 or newer (tested on 621.01) | – |
| Disk space | About 20 GB, plus room for the package cache | About 0.5 GB for the editor only |
| FFmpeg | A full build with Rubber Band, on `PATH` | Required |

You don't need the CUDA Toolkit. The required runtime files come with the Python packages.

## Installation

Zero Voice is installed from source. Everything stays inside the cloned folder, and no system Python is changed.

**1. Install Git, uv and FFmpeg**, then open a new PowerShell window:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
```

**2. Get the code and prepare the session:**

```powershell
git clone https://github.com/nasirxs/ZeroVoice.git
cd ZeroVoice
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
. .\scripts\zv-env.ps1
uv python install 3.12
```

`zv-env.ps1` keeps Python, packages and caches inside this folder. Run it again in every new PowerShell window. The
execution-policy line applies to the current window only.

**3. Create the three Python environments** (about 6 GB):

```powershell
foreach ($name in 'app', 'qwen3tts', 'whisper') {
    $env:UV_PROJECT_ENVIRONMENT = "$env:ZV_ROOT\envs\$name"
    uv sync --frozen --python 3.12 --project "$env:ZV_ROOT\engines\$name"
}
```

For the editor without AI features, create only `app` and skip step 4.

**4. Download the models** (about 7 GB for the first two):

```powershell
$py = '.\envs\qwen3tts\Scripts\python.exe'
& $py -I scripts\download_model.py Qwen/Qwen3-TTS-12Hz-1.7B-Base fd4b254389122332181a7c3db7f27e918eec64e3
& $py -I scripts\download_model.py Systran/faster-whisper-large-v3 edaa852ec7e145841d8ffdb056a99866b5f0a478
```

Optional, for the experimental accent takes (about 4.3 GB):

```powershell
& $py -I scripts\download_model.py Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign 5ecdb67327fd37bb2e042aab12ff7391903235d3
& $py -I scripts\download_model.py myshell-ai/OpenVoiceV2 f36e7edfe1684461a8343844af60babc2efbb727 --include "converter/*"
& $py -I scripts\download_model.py M4869/WavMark 0ad3c7b74f641bddb61f6b85cdf2de0d93a5bfef
```

**5. Check the GPU and create the shortcut:**

```powershell
& $py -I scripts\gpu_check.py
.\scripts\make_shortcut.ps1 -Desktop
```

Start Zero Voice from the new Desktop shortcut. More detail, including testing and building a Setup program, is in the
[developer setup guide](docs/SETUP.md).

## Usage

### Make your first voice-over

1. **Add a voice.** Click **＋** next to the voice list, name the voice, confirm consent, and choose 30–60 seconds of
   clear speech. The [recording guide](docs/RECORDING_GUIDE.md) has tips and a text to read.
2. **Write.** Paste your script into the Script panel.
3. **Generate.** Press **Ctrl+G**. Sentences appear on the timeline as they finish.
4. **Review.** Click **Inspect All**, then regenerate the flagged sentences. Listen before you publish: the check
   compares words, not accent or tone.
5. **Master and export.** Choose a preset, then export to the format you need.

**View › Beginner Mode** guides you through these steps. The [user guide](docs/USER_GUIDE.md) covers everything else.

### Command-line examples

Master an existing recording (the input file is never changed):

```powershell
.\envs\qwen3tts\Scripts\python.exe -I scripts\zv_master.py narration.wav --preset podcast_pro --channels stereo
```

Transcribe audio, detecting the language automatically:

```powershell
.\envs\whisper\Scripts\python.exe -I scripts\zv_transcribe.py interview.mp3 --language auto --out-dir transcripts
```

Compare a recording with its script:

```powershell
.\envs\qwen3tts\Scripts\python.exe -I scripts\zv_inspect.py inspect narration.wav --script script.txt
```

## Configuration

Zero Voice needs no API keys, credentials or `.env` file. Settings are in **Edit › Preferences** and are saved in the
`config` folder, which Git ignores.

## Project structure

```
src/zerovoice/   app (desktop UI), worker (GPU jobs), engines, inspector, project, install
engines/         locked dependencies for each Python environment
scripts/         launcher, setup helpers and command-line tools
tests/           automated tests
docs/            user and developer documentation
```

The interface, the voice engine and Whisper run in separate processes, so the window stays responsive and only one
large model uses the GPU at a time. See [Architecture](docs/ARCHITECTURE.md).

## Documentation

| For users | For developers |
|---|---|
| [User guide](docs/USER_GUIDE.md) | [Developer setup](docs/SETUP.md) |
| [Recording guide](docs/RECORDING_GUIDE.md) | [Architecture](docs/ARCHITECTURE.md) |
| [Backup and recovery](docs/BACKUP_AND_RECOVERY.md) | [Quality Inspector](docs/INSPECTOR.md) |
| [Hardware compatibility](docs/HARDWARE_COMPATIBILITY.md) | [Installer](docs/INSTALLER.md) |
| [Known issues](docs/KNOWN_ISSUES.md) | [Production package](docs/PRODUCTION_PACKAGE.md) and [metadata format](docs/METADATA_SCHEMA.md) |

## Responsible use

Clone only your own voice, or a voice whose owner has given you clear permission. Don't use Zero Voice to impersonate
people, mislead listeners or commit fraud. Tell your audience about synthetic speech where the law or a platform
requires it. The consent record is a safeguard, not legal proof: you are responsible for how you use a voice.

## Contributing

Bug reports and pull requests are welcome. The [contributing guide](CONTRIBUTING.md) explains how to report a bug
safely and which tests cover which part of the app. Before you open a pull request:

- Run the tests that cover your change ([how to test](docs/SETUP.md#run-the-tests)).
- Never commit voice recordings, speaker embeddings, projects, models or generated audio.
- Check the licence of any new dependency or model against [Licensing](docs/LICENSING.md).

## License

The Zero Voice source code is released under the [MIT License](LICENSE).

Third-party components keep their own licences, which matter if you redistribute them. In particular, Qt for Python is
LGPL-3.0, the recommended FFmpeg build is GPL-3.0, and the NVIDIA libraries are proprietary. None of these are included
in this repository. See [Licensing](docs/LICENSING.md) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## Acknowledgements

Zero Voice builds on [Qwen3-TTS](https://huggingface.co/Qwen), [Faster Whisper](https://github.com/SYSTRAN/faster-whisper),
[OpenAI Whisper](https://github.com/openai/whisper), [OpenVoice](https://github.com/myshell-ai/OpenVoice),
[PySide6](https://doc.qt.io/qtforpython/), [PyTorch](https://pytorch.org), [FFmpeg](https://ffmpeg.org) and
[Rubber Band](https://breakfastquay.com/rubberband/).
