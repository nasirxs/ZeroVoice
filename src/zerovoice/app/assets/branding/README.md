# Zero Voice branding (official, owner-approved — Phase 6G)

| File | Used for |
|---|---|
| `ZeroVoice.ico` (16, 24, 32, 48, 64, 128, 256 px, transparent) | window + taskbar icon, `Zero Voice.lnk` shortcuts; **future executable (`--icon`) and installer (`SetupIconFile`) icon** |
| `ZeroVoice-logo.png` (1024 × 1024, transparent) | About box, large icon sizes; future installer artwork |

Rules: use the files exactly as supplied — no redrawing, recolouring, effects or re-encoding. `tests/test_branding.py`
pins their SHA-256; replacing them is an owner decision (update the hashes in the same commit).
Code: `zerovoice.app.icons` (`APP_ICO`, `LOGO_PNG`, `app_icon()`, `logo_pixmap()`, `APP_USER_MODEL_ID`).
`assets/zerovoice.svg` / `zerovoice.ico` are the old placeholder, used only if these files are missing.
