# Zero Voice — Backup and Recovery

Everything Zero Voice cannot download again is **your data**. Back it up regularly to a second drive or an encrypted
external disk you control. Never upload voice data to cloud services you have not chosen deliberately.

## What to back up

| Data | Installed copy (default) | Source copy (inside the cloned folder) | Why it matters |
|---|---|---|---|
| Projects (`.zvproj`) | `Documents\Zero Voice\Projects` | `projects` | timelines, takes, edits |
| Recordings | `Documents\Zero Voice\Recordings` | `projects\Recordings` | original microphone recordings (never re-creatable) |
| Voice library | `Documents\Zero Voice\Voice Library` | `voice_samples` | voice profiles: reference audio, embeddings (`.pt`), **consent records** |
| Settings and presets | `Documents\Zero Voice\Settings` | `config` | `zerovoice.ini`, `user_presets.json`, `updates.json` |
| Exports | `Documents\Zero Voice\Exports` | `projects\exports`, `output` | finished masters (re-creatable from projects, but slow) |
| Crash-recovery autosaves | `%LOCALAPPDATA%\Zero Voice\cache\workspace` | `cache\workspace` | only needed right after a crash |

Not needed: the application, Python environments and AI models — Zero Voice Setup reinstalls them (models are
pinned and checksum-verified). Optionally keep the package cache (`cache\uv`) and model folder to reinstall offline.

The voice library and recordings are biometric personal data. Keep the backup encrypted (e.g. BitLocker To Go) and
keep consent records together with each voice profile — profiles without consent are refused by Zero Voice.

## Making a backup (no terminal needed)

1. Close Zero Voice (so projects and settings are saved).
2. Copy the folders in the table to the backup drive, keeping their names (File Explorer copy is enough).
3. Single voices can also be exported as a profile package from the Voice panel (`.zvprofile`, includes the consent
   record).

For a scripted copy (advanced): `robocopy <folder> <backup>\<name> /E /COPY:DAT /DCOPY:T /R:1 /W:1` per folder
— it copies, never deletes on the source.

## Restoring

1. Install Zero Voice (Recommended or the components you used) with Zero Voice Setup.
2. On the Locations page either point the data folders at the restored folders, or install with the defaults and
   copy the backed-up folders into `Documents\Zero Voice\` (Projects, Recordings, Voice Library, Settings).
3. Start Zero Voice: voices appear in the voice list, projects open from File > Open.
   Voice profiles imported as `.zvprofile` packages are checked for their consent record.

## After a Windows or drive failure

1. Reinstall Windows / replace the drive; install the NVIDIA driver from nvidia.com (Zero Voice never changes display
   drivers; see HARDWARE_COMPATIBILITY.md for the tested version).
2. Run Zero Voice Setup. With an offline package folder and model folder from the backup, choose *Offline* and add the
   model folder as a model source — nothing is downloaded and every file is checksum-verified.
3. Restore the data folders as above.

## Repair and uninstall keep your data

- Repair only replaces damaged application, environment and model files.
- Uninstall removes the application, its environments, Setup-placed models, shortcuts and registrations. Projects,
  recordings, the voice library, exports and settings are always kept; the cache only if you choose so.
- Components & Updates never touches projects, recordings, voices, presets or consent records.
