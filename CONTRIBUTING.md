# Contributing to Zero Voice

Bug reports, documentation fixes and pull requests are welcome.

## Report a bug

Open an [issue](https://github.com/nasirxs/ZeroVoice/issues) and include:

- the version from the About dialog, your Windows version, and your GPU and NVIDIA driver version;
- what you did, what you expected and what happened;
- the exact message from the **Log** tab, if there is one.

**Issues are public.** Don't attach voice recordings, `.zvproj` or `.zvprofile` files, or anything from your
`voice_samples` folder. Remove your Windows username from file paths before you paste a log. If a problem depends on
audio, describe it or use a generated test tone.

Check [Known issues](docs/KNOWN_ISSUES.md) first. Results from hardware other than the
[tested computer](docs/HARDWARE_COMPATIBILITY.md) are especially useful, including reports that everything worked.

## Set up

Follow the installation steps in the [README](README.md#installation), then read [Developer setup](docs/SETUP.md). For
work on the editor, recording, mastering or export, the `app` environment and FFmpeg are enough for most tests.

## Choose the right tests

Run the tests for the part you changed. Pass one or more names to the test runner:

```powershell
.\envs\app\Scripts\python.exe -I scripts\dev\run_suite.py test_timeline_ui test_project_edit
```

| You changed | Run |
|---|---|
| Timeline and editing | `test_project_edit` `test_timeline_ui` `test_sync_playhead` |
| Saving and opening projects | `test_project_container` `test_project_session` |
| Recording and cleanup | `test_recording` `test_cleanup` |
| Export, subtitles and metadata | `test_export_formats` `test_metadata_export` `test_package` |
| Mastering (needs the `qwen3tts` environment) | `test_mastering` |
| Quality Inspector | `test_inspector_reliability` |
| Window layout, panels and icons | `test_app_shell` `test_layout` `test_panels` `test_ui_polish` |
| Voice settings and profiles | `test_voice_expert` `test_profile_manager` `test_profile_package` |
| Voice generation (needs a GPU and the models) | `test_public_workflow_gpu` |
| Setup and updates | `test_installer` `test_updates` |

Names match by substring, so `test_recording` also runs `test_recording_studio`. Some tests are skipped when they need
an unpublished reference voice or a built Setup program. Say in your pull request which tests you ran and which were
skipped.

## Rules for changes

- **Keep it offline.** No accounts, telemetry, activation or required online services.
- **Keep consent checks.** A voice without a consent record must stay unusable.
- **Never change original recordings.** Edits, cleanup and mastering always write new files.
- **Keep the interface separate from the AI engines.** Code in `src/zerovoice/app` must not import PyTorch; models run
  in the worker process, one large model at a time.
- **Don't weaken a test to make it pass.** Explain in the pull request if the expected behaviour has changed.
- **Check licences.** Compare every new dependency or model with [Licensing](docs/LICENSING.md). Non-commercial and
  research-only models can't be accepted.
- **Never commit** voice recordings, speaker embeddings, projects, generated audio, models or credentials.

## Open a pull request

Keep each pull request to one topic. Describe the problem, the change and how you tested it, and update the
documentation when behaviour changes. Contributions are accepted under the project's [MIT License](LICENSE).
