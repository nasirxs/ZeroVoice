"""Custom voice presets (Phase 6B): the owner's own combinations of style, voice, model settings, post-processing and
accent, stored locally in config/user_presets.json (Git-ignored).

Factory/approved presets (src/zerovoice/style_presets.json) are never written here or anywhere else: they are
protected — they can be duplicated into a custom preset, but not renamed, changed or deleted. A custom preset stores
the EXACT values (generation parameters that differ from the model defaults, and post-processing settings), so
applying it reproduces the same configuration.

Phase 6M-A/B: this store is also the Voice Profile Manager's store (no second profile system). A profile = a preset:
voice identity/performance (voices.py id), generation method (base style + accent), model settings (params), seed,
pauses + speed/volume/pitch + Final Studio tone/de-esser/true-peak protection (post, absolute values), and mastering.
Format 2 adds 15 favourite slots and a preferred default for new projects. A slot holds a reference: a preset id
(factory style or custom) or "voice:<voice id>" (a voice profile alone). Projects keep their own copy of every
setting, so changing or deleting a profile never changes an existing project or its audio.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from . import postfx

from zerovoice.paths import CONFIG as _CONFIG  # noqa: E402
STORE = _CONFIG / "user_presets.json"
FIELDS = ("name", "base", "voice", "params", "post", "accent", "seed", "mastering", "cleanup")
SLOTS = 15
VOICE_REF = "voice:"


class PresetError(ValueError):
    pass


class UserPresets:
    def __init__(self, path: Path = STORE, factory: dict | None = None):
        self.path = Path(path)
        if factory is None:
            from .presets import load_style_presets
            factory = load_style_presets()
        self.factory = factory
        self.items: dict[str, dict] = {}
        self.favorites: list[str | None] = [None] * SLOTS
        self.default: str | None = None
        self.load()

    # ---------- persistence ----------
    def load(self):
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        self.items = d.get("presets", {}) or {}
        fav = list(d.get("favorites") or [])[:SLOTS]          # format 1 files have none
        self.favorites = [r if isinstance(r, str) and r else None for r in fav] + [None] * (SLOTS - len(fav))
        self.default = d.get("default") or None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"format": 2, "presets": self.items, "favorites": self.favorites,
                                   "default": self.default}, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ---------- queries ----------
    def names(self) -> set[str]:
        return {d["name"].casefold() for d in self.items.values()} | \
               {v.get("name", k).casefold() for k, v in self.factory.items()} | {k.casefold() for k in self.factory}

    def get(self, pid: str) -> dict:
        if pid in self.items:
            return self.items[pid]
        if pid in self.factory:
            return self.factory_settings(pid)
        raise PresetError(f"Unknown preset '{pid}'.")

    def factory_settings(self, pid: str) -> dict:
        """A factory preset as settings: its style with model defaults, no post-processing, original accent."""
        f = self.factory[pid]
        return {"name": f.get("name") or pid.replace("_", " ").title(), "base": pid, "voice": None, "params": {}, "post": {},
                "accent": "signature", "seed": None, "mastering": f.get("mastering"), "cleanup": None,
                "factory": True}

    # ---------- edits (factory presets are refused) ----------
    def _check_name(self, name: str, ignore: str | None = None):
        name = (name or "").strip()
        if not name or len(name) > 60:
            raise PresetError("A preset name of 1-60 characters is required.")
        taken = self.names() - ({self.items[ignore]["name"].casefold()} if ignore in self.items else set())
        if name.casefold() in taken:
            raise PresetError(f"A preset named '{name}' already exists.")
        return name

    def _clean(self, d: dict) -> dict:
        if d.get("base") not in self.factory:
            raise PresetError("A custom preset must be based on one of the factory styles.")
        seed = d.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 31):
            raise PresetError("Seed must be a whole number from 0 to 2147483647.")
        m = d.get("mastering") or None
        if m is not None and (not isinstance(m, dict) or set(m) - {"preset", "channels"}
                              or m.get("channels") not in (None, "mono", "stereo")):
            raise PresetError("Mastering settings must be {preset, channels}.")
        return {"base": d["base"], "voice": d.get("voice"), "params": dict(d.get("params") or {}),
                "post": postfx.compact(d.get("post") or {}), "accent": d.get("accent") or "signature",
                "seed": seed, "mastering": dict(m) if m else None, "cleanup": self._cleanup(d.get("cleanup"))}

    @staticmethod
    def _cleanup(c):
        """6N-B cleanup settings (None = off). A room-tone profile belongs to a project, not to a profile."""
        if not c:
            return None
        from .cleanup import CleanupError, is_neutral, normalize
        try:
            n = normalize({**c, "profile": None})
        except (CleanupError, TypeError, ValueError) as e:
            raise PresetError(f"Invalid cleanup settings: {e}") from e
        return None if is_neutral(n) else {k: v for k, v in n.items() if k != "profile"}

    def create(self, name: str, settings: dict) -> str:
        pid = f"user_{uuid.uuid4().hex[:8]}"
        self.items[pid] = {"name": self._check_name(name), **self._clean(settings),
                           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.save()
        return pid

    def update(self, pid: str, settings: dict):
        self._own(pid)
        self.items[pid].update(self._clean(settings), modified=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.save()

    def duplicate(self, pid: str, name: str | None = None) -> str:
        src = self.get(pid)
        base = name or f"{src['name']} copy"
        n, cand = 2, base
        while name is None and cand.casefold() in self.names():
            cand = f"{base} {n}"; n += 1
        return self.create(cand, src)

    def rename(self, pid: str, name: str):
        self._own(pid)
        self.items[pid]["name"] = self._check_name(name, ignore=pid)
        self.save()

    def delete(self, pid: str):
        """Only the profile goes: favourites/default pointing at it are cleared; projects keep their settings."""
        self._own(pid)
        del self.items[pid]
        self.favorites = [None if r == pid else r for r in self.favorites]
        if self.default == pid:
            self.default = None
        self.save()

    # ---------- favourites (15 slots) and the default for new projects ----------
    def ref_name(self, ref: str | None) -> str | None:
        if not ref:
            return None
        if ref.startswith(VOICE_REF):
            return ref[len(VOICE_REF):]
        try:
            return self.get(ref)["name"]
        except PresetError:
            return None

    def is_protected(self, ref: str) -> bool:
        return ref.startswith(VOICE_REF) or ref in self.factory

    def _check_ref(self, ref: str):
        if not isinstance(ref, str) or not ref:
            raise PresetError("Nothing to assign.")
        if not ref.startswith(VOICE_REF) and ref not in self.items and ref not in self.factory:
            raise PresetError(f"Unknown profile '{ref}'.")

    def _slot(self, slot: int) -> int:
        if not isinstance(slot, int) or not 0 <= slot < SLOTS:
            raise PresetError(f"Favourite slots are 01-{SLOTS:02d}.")
        return slot

    def set_favorite(self, slot: int, ref: str | None):
        if ref is not None:
            self._check_ref(ref)
        self.favorites[self._slot(slot)] = ref
        self.save()

    def move_favorite(self, src: int, dst: int):
        """Rearrange: swap two slots (moving onto an empty slot just moves it)."""
        a, b = self._slot(src), self._slot(dst)
        self.favorites[a], self.favorites[b] = self.favorites[b], self.favorites[a]
        self.save()

    def set_default(self, ref: str | None):
        if ref is not None:
            self._check_ref(ref)
        self.default = ref
        self.save()

    def resolve(self, ref: str) -> dict:
        """Settings to load for a reference (a voice reference changes only the voice)."""
        self._check_ref(ref)
        if ref.startswith(VOICE_REF):
            return {"name": ref[len(VOICE_REF):], "voice": ref[len(VOICE_REF):], "voice_only": True}
        return {"id": ref, **self.get(ref)}

    def _own(self, pid: str):
        if pid in self.factory:
            raise PresetError("Factory and approved presets are protected: duplicate it to make changes.")
        if pid not in self.items:
            raise PresetError(f"Unknown preset '{pid}'.")
