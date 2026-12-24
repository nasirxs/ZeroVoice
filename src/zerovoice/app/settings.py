"""Application settings (INI in the layout's config folder, git-ignored). Typed accessors with defaults."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from zerovoice.paths import APP as ROOT, CONFIG, EXPLICIT, EXPORTS, PROJECTS, RECORDINGS  # noqa: E402
CONFIG_FILE = CONFIG / "zerovoice.ini"

DEFAULTS = {
    "ui/theme": "dark",                  # dark | light
    "ui/mode": "expert",                 # beginner | expert
    "engine/idle_unload_min": 10,
    "engine/stock_fallback": False,
    "paths/projects": str(PROJECTS),
    # 6H-A: own locations when Setup chose them; "" = follow the projects folder (<projects>\Recordings, \exports)
    "paths/recordings": str(RECORDINGS) if "recordings" in EXPLICIT else "",
    "paths/exports": str(EXPORTS) if "exports" in EXPLICIT else "",
    "paths/audacity": "",
    "recent/projects": "",
    "regen/max_attempts": 3,
    "regen/max_total": 8,
    "regen/max_errors": 0,
    "audio/device": "",
    "audio/input_device": "",
    "paths/workspace": "",               # 6P: private working folders ("" = <cache>\workspace)
    "paths/last_project_dir": "",
    "paths/last_profile_dir": "",
    "sections/gap_s": 1.0,                 # 6J-A pause before an added section
    "subtitles/max_chars": 42,             # 6J-A subtitle segmentation
    "subtitles/max_lines": 2,
    "subtitles/max_duration": 6.0,          # 6M-C: last .zvprofile import / export folder
    "project/autosave_s": 120,           # 6P: crash-recovery autosave of the working folder
    "audio/input_exclusive": True,       # WASAPI exclusive: unprocessed capture; never changes Windows settings
    "audio/input_bits": "{}",            # verified bit depth per input device label (measure_bits), JSON
    "audio/blocksize": 1024,
    "ui/favorites_collapsed": False,
    "ui/expert_folded": "Texture · sub-talker|Length limit|Mastering (timeline mix)|Regeneration limits",     # favourites section folded to give the script more room
    "ui/auto_fit": True,                 # fit the timeline to the window after generating
    "workflow/auto_inspect": False,      # Generate → Inspect
    "workflow/auto_master": True,        # → Master with the style's preset (raw takes never change)
}
_TYPES = {k: type(v) for k, v in DEFAULTS.items()}


class AppSettings:
    def __init__(self, path: Path = CONFIG_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.q = QSettings(str(path), QSettings.IniFormat)

    def get(self, key: str):
        v = self.q.value(key, DEFAULTS[key])
        t = _TYPES[key]
        if t is bool:
            return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        try:
            return t(v)
        except (TypeError, ValueError):
            return DEFAULTS[key]

    def set(self, key: str, value):
        if key not in DEFAULTS:
            raise KeyError(key)
        self.q.setValue(key, value)
        self.q.sync()

    def raw(self) -> QSettings:
        return self.q
