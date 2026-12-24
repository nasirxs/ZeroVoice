"""Phase 6N-B: Cleanup panel (right dock) - offline noise reduction and audio cleanup for timeline clips.

Works on microphone recordings, imported audio and generated narration: selected clips, a selected range (clips are
split at the range edges) or the entire narration (Voice track). Every cleaned clip keeps a link to its original
source (`raw_source`) and is always rendered from that original, never from an earlier cleaned copy; the original
file is never modified. Cleaned audio is a new WAV (48 kHz float) in a `clean` folder next to the recordings and is
used by playback, mastering and export like any clip source. Apply / Reset are undoable (Ctrl+Z / Ctrl+Y).
Offline processing only: there is no real-time noise cancellation while recording.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget)

from ... import cleanup as C
from ...project import edit_ops as E

SCOPES = (("clips", "Selected clips"), ("range", "Selected range"), ("narration", "Entire narration"))


class _Job(QRunnable):
    def __init__(self, fn, done):
        super().__init__()
        self.fn, self.done = fn, done

    def run(self):
        try:
            r = self.fn()
        except Exception as e:                    # reported in the panel, never raised in the pool
            r = e
        self.done.emit(r)


class _Bus(QObject):
    done = Signal(object)


class CleanupPanel(QWidget):
    settings_changed = Signal()

    def __init__(self, editor, progress=None, save_reference=None):
        super().__init__()
        self.ed, self.progress, self.save_reference = editor, progress or (lambda text: None), save_reference
        self.profile: dict | None = None             # room-tone reference {"key", "a", "b"} (source frames)
        self.busy = False
        self._bus = _Bus(); self._bus.done.connect(self._finished)
        self._after = None
        self._ab: dict | None = None                 # preview state: {"a": key, "b": key, "start": int, "frames": int}
        inner = QWidget(); v = QVBoxLayout(inner); v.setContentsMargins(6, 6, 6, 6); v.setSpacing(6)

        g = QGroupBox("Noise reduction"); gl = QGridLayout(g); gl.setSpacing(4)
        self.mode = QComboBox()
        for m in C.MODES:
            self.mode.addItem(m.capitalize(), m)
        self.mode.setToolTip("Off by default. Light / Medium / Strong are presets; Custom uses your strength.")
        self.strength = QSlider(Qt.Horizontal); self.strength.setRange(int(C.STRENGTH[0]), int(C.STRENGTH[1]))
        self.strength_lbl = QLabel(""); self.strength_lbl.setMinimumWidth(42)
        self.adaptive = QCheckBox("Adaptive"); self.adaptive.setToolTip("Follow slow changes of the background noise.")
        gl.addWidget(QLabel("Mode"), 0, 0); gl.addWidget(self.mode, 0, 1, 1, 2)
        gl.addWidget(QLabel("Strength"), 1, 0); gl.addWidget(self.strength, 1, 1); gl.addWidget(self.strength_lbl, 1, 2)
        gl.addWidget(self.adaptive, 2, 0, 1, 3)
        self.b_capture = QPushButton("Capture noise profile")
        self.b_capture.setToolTip("Select a few tenths of a second of room tone (no speech) on the timeline, then "
                                  "click. Without a profile the quietest 0.5 s of each clip is used.")
        self.b_clear = QToolButton(); self.b_clear.setText("✕"); self.b_clear.setToolTip("Forget the noise profile")
        row = QHBoxLayout(); row.addWidget(self.b_capture, 1); row.addWidget(self.b_clear); gl.addLayout(row, 3, 0, 1, 3)
        self.profile_lbl = QLabel(""); self.profile_lbl.setObjectName("muted"); self.profile_lbl.setWordWrap(True)
        gl.addWidget(self.profile_lbl, 4, 0, 1, 3)
        gl.setColumnStretch(1, 1)
        v.addWidget(g)

        g = QGroupBox("Filters"); gl = QGridLayout(g); gl.setSpacing(4)
        self.hum = QComboBox()
        for t, d in (("Off", 0), ("50 Hz", 50), ("60 Hz", 60)):
            self.hum.addItem(t, d)
        self.hum.setToolTip("Electrical hum: notches at the mains frequency and 3 harmonics (zero-phase).")
        self.hp = QSlider(Qt.Horizontal); self.hp.setRange(0, C.HIGHPASS[1]); self.hp.setSingleStep(5)
        self.hp.setToolTip("High-pass for low-frequency rumble (zero-phase). 0 = off.")
        self.hp_lbl = QLabel(""); self.hp_lbl.setMinimumWidth(42)
        self.gate = QCheckBox("Noise gate (gentle, −12 dB max)")
        self.gate.setToolTip("Lowers pauses only; breaths stay audible. Off by default.")
        gl.addWidget(QLabel("Hum"), 0, 0); gl.addWidget(self.hum, 0, 1, 1, 2)
        gl.addWidget(QLabel("High-pass"), 1, 0); gl.addWidget(self.hp, 1, 1); gl.addWidget(self.hp_lbl, 1, 2)
        gl.addWidget(self.gate, 2, 0, 1, 3)
        gl.setColumnStretch(1, 1)
        v.addWidget(g)

        g = QGroupBox("Apply"); gv = QVBoxLayout(g); gv.setSpacing(4)
        self.scope = QComboBox()
        for k, t in SCOPES:
            self.scope.addItem(t, k)
        self.scope.setItemData(2, "Every clip on the timeline: generated narration, recordings and imports",
                               Qt.ToolTipRole)
        gv.addWidget(self.scope)
        grid = QGridLayout(); grid.setSpacing(4)
        self.b_preview = QPushButton("▶ Preview"); self.b_preview.setToolTip("Hear the cleaned audio (nothing changes)")
        self.b_ab = QPushButton("A/B"); self.b_ab.setCheckable(True)
        self.b_ab.setToolTip("Switch between original (A) and cleaned (B) at the same position")
        self.b_apply = QPushButton("Apply"); self.b_apply.setObjectName("primary")
        self.b_reset = QPushButton("Reset to original")
        self.b_reset.setToolTip("Put the original audio back on the chosen clips (undoable)")
        self.b_undo = QToolButton(); self.b_undo.setText("↶"); self.b_undo.setToolTip("Undo (Ctrl+Z)")
        self.b_redo = QToolButton(); self.b_redo.setText("↷"); self.b_redo.setToolTip("Redo (Ctrl+Y)")
        for b in (self.b_preview, self.b_ab, self.b_apply, self.b_reset):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        grid.addWidget(self.b_preview, 0, 0); grid.addWidget(self.b_ab, 0, 1)
        grid.addWidget(self.b_apply, 1, 0, 1, 2)
        ur = QHBoxLayout(); ur.addWidget(self.b_reset, 1); ur.addWidget(self.b_undo); ur.addWidget(self.b_redo)
        grid.addLayout(ur, 2, 0, 1, 2)
        gv.addLayout(grid)
        self.status = QLabel("Off — audio is not processed."); self.status.setWordWrap(True)
        self.status.setObjectName("muted"); gv.addWidget(self.status)
        self.b_ref = QPushButton("Save cleaned as Voice Reference…")
        self.b_ref.setToolTip("Create a voice profile from the cleaned clip (consent record required)")
        gv.addWidget(self.b_ref)
        note = QLabel("Offline cleanup (FFmpeg). Originals are never changed; each clip is cleaned from its "
                      "original. No real-time noise cancellation.")
        note.setObjectName("muted"); note.setWordWrap(True); gv.addWidget(note)
        v.addWidget(g); v.addStretch(1)
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(inner)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sa.setFrameShape(QScrollArea.NoFrame)
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0); outer.addWidget(sa)

        for w, sig in ((self.mode, "currentIndexChanged"), (self.hum, "currentIndexChanged"), (self.hp, "valueChanged"),
                       (self.strength, "valueChanged"), (self.adaptive, "toggled"), (self.gate, "toggled")):
            getattr(w, sig).connect(self._changed)
        self.b_capture.clicked.connect(self.capture_profile)
        self.b_clear.clicked.connect(lambda: self._set_profile(None))
        self.b_preview.clicked.connect(self.preview)
        self.b_ab.toggled.connect(self._ab_toggled)
        self.b_apply.clicked.connect(self.apply)
        self.b_reset.clicked.connect(self.reset)
        self.b_undo.clicked.connect(self.ed.undo.undo)
        self.b_redo.clicked.connect(self.ed.undo.redo)
        self.b_ref.clicked.connect(self.save_as_reference)
        self.set_settings(None)

    # ---------- settings ----------
    def settings(self) -> dict:
        return C.normalize({"mode": self.mode.currentData(), "strength": float(self.strength.value()),
                            "adaptive": self.adaptive.isChecked(), "hum": self.hum.currentData(),
                            "highpass": self.hp.value(), "gate": self.gate.isChecked(), "profile": self.profile})

    def profile_settings(self) -> dict | None:
        """For saved profiles: None when off (the room-tone profile stays with the project)."""
        s = self.settings()
        return None if C.is_neutral(s) else {k: v for k, v in s.items() if k != "profile"}

    def set_settings(self, s: dict | None):
        d = C.normalize({**(s or {}), "profile": self.profile})
        ws = (self.mode, self.strength, self.adaptive, self.hum, self.hp, self.gate)
        for w in ws:
            w.blockSignals(True)
        self.mode.setCurrentIndex(self.mode.findData(d["mode"])); self.strength.setValue(int(round(d["strength"])))
        self.adaptive.setChecked(d["adaptive"]); self.hum.setCurrentIndex(self.hum.findData(d["hum"]))
        self.hp.setValue(d["highpass"]); self.gate.setChecked(d["gate"])
        for w in ws:
            w.blockSignals(False)
        self._changed(emit=False)

    def _changed(self, *_, emit=True):
        m = self.mode.currentData()
        if m in C.PRESETS:                                  # presets show their values; Custom edits them
            for w, val in ((self.strength, C.PRESETS[m]["strength"]), (self.hp, C.PRESETS[m]["highpass"])):
                w.blockSignals(True); w.setValue(int(val)); w.blockSignals(False)
        self.strength.setEnabled(m == "custom"); self.adaptive.setEnabled(m != "off")
        self.hp.setEnabled(m in ("off", "custom"))
        self.b_capture.setEnabled(m != "off")
        self.strength_lbl.setText(f"{self.strength.value()} dB" if m != "off" else "—")
        self.hp_lbl.setText(f"{self.hp.value()} Hz" if self.hp.value() else "Off")
        self.profile_lbl.setText(self._profile_text())
        self.b_clear.setEnabled(self.profile is not None)
        self._update_buttons()
        if emit:
            self.settings_changed.emit()

    def _profile_text(self) -> str:
        if self.profile is None:
            return "Noise profile: automatic (quietest 0.5 s of each clip)."
        return f"Noise profile: captured room tone, {(self.profile['b'] - self.profile['a']) / 48000:.2f} s."

    def _set_profile(self, p):
        self.profile = p
        self._changed()

    def _update_buttons(self):
        neutral = C.is_neutral(self.settings())
        for b in (self.b_preview, self.b_apply):
            b.setEnabled(not self.busy and not neutral)
        self.b_ab.setEnabled(self._ab is not None and not self.busy)
        self.b_reset.setEnabled(not self.busy)
        self.b_ref.setEnabled(not self.busy and self.save_reference is not None)
        if neutral and not self.busy:
            self.status.setText("Off — audio is not processed.")

    # ---------- targets ----------
    def targets(self, scope: str | None = None, project=None):
        """(project, [(track_id, clip)]): for "range" the project has the clips split at the range edges."""
        ed, p = self.ed, project or self.ed.project
        scope = scope or self.scope.currentData()
        s = ed.canvas.sel
        if scope == "narration":
            out = [(t.id, c) for t in p.tracks for c in t.clips]
            if not out:
                raise C.CleanupError("The timeline has no clips to clean.")
            return p, out
        tracks = s.tracks or tuple(t.id for t in p.tracks)
        if scope == "range":
            if s.empty:
                raise C.CleanupError("Select a range on the timeline first.")
            for tid in tracks:
                p = E.split(E.split(p, s.a, [tid]), s.b, [tid])
            return p, [(t.id, c) for t in p.tracks if t.id in tracks for c in t.clips if c.position >= s.a and c.end <= s.b]
        if not s.empty:
            out = [(t.id, c) for t in p.tracks if t.id in tracks for c in t.clips if c.position < s.b and c.end > s.a]
        else:
            out = []
            for at in dict.fromkeys((s.a, ed.play_from)):
                out = [(t.id, c) for t in p.tracks if t.id in tracks for c in t.clips if c.position <= at < c.end]
                if out:
                    break
            last = getattr(ed, "_last_rec_clip", None)
            if not out and last:
                out = [(t.id, c) for t in p.tracks for c in t.clips if c.id == last]
            if not out and s.tracks:
                one = [(t.id, c) for t in p.tracks if t.id in s.tracks for c in t.clips]
                out = one if len(one) == 1 else []
        if not out:
            raise C.CleanupError("Select the clips to clean (drag across them on the timeline).")
        return p, out

    # ---------- rendering (worker thread) ----------
    def _clean_folder(self) -> Path:
        f = Path(self.ed.record_folder()) if self.ed.record_folder else self.ed.sources.folder
        return f / "clean"

    def _render(self, raw_key: str, s: dict) -> tuple[str, str]:
        """Clean the whole original source once per (source, settings): (cache key, wav path)."""
        src = self.ed.sources
        path = self._clean_folder() / f"{raw_key}.{C.settings_key(s)}.wav"
        if not path.is_file():
            x = np.asarray(src.audio(raw_key))
            room = None
            if s["profile"]:
                pr = s["profile"]
                room = np.asarray(src.audio(pr["key"])[pr["a"]:pr["b"]])
            y = C.render(x, 48000, s, room=room)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".partial.wav")
            sf.write(tmp, y, 48000, subtype="FLOAT")
            tmp.replace(path)
        return src.prepare(path), str(path)

    def _run(self, text, fn, after):
        if self.busy:
            return
        self.busy, self._after = True, after
        self.progress(text)
        self._update_buttons()
        QThreadPool.globalInstance().start(_Job(fn, self._bus.done))

    def _finished(self, r):
        self.busy = False
        self.progress(None)
        after, self._after = self._after, None
        if isinstance(r, Exception):
            self.status.setText(f"Cleanup failed: {r}")
            self.ed.log.emit(f"Cleanup failed: {r}")
        elif after:
            after(r)
        self._update_buttons()

    def _measure_text(self, pairs) -> str:
        """pairs: [(raw_key, clean_key, src_in, src_out)] - measured over up to 60 s of the cleaned clips."""
        a, b, n = [], [], 0
        for rk, ck, i, o in pairs:
            o = min(o, i + 60 * 48000 - n)
            if o <= i:
                break
            a.append(np.asarray(self.ed.sources.audio(rk)[i:o])); b.append(np.asarray(self.ed.sources.audio(ck)[i:o]))
            n += o - i
        m = C.measure(np.concatenate(a), np.concatenate(b), 48000) if a else None
        if m is None:
            return "Noise reduction not measurable here (no clear pauses between speech)."
        return (f"Measured: noise floor {m['floor_before']:.1f} → {m['floor_after']:.1f} dBFS "
                f"(−{m['reduction_db']:.1f} dB) · speech {m['speech_before']:.1f} → {m['speech_after']:.1f} dBFS "
                f"({m['speech_change_db']:+.1f} dB)")

    def _warn(self, e):
        """Nothing was processed: a clear warning (never a success message)."""
        self.status.setText(f"Warning: nothing processed — {e}")
        self.ed.log.emit(f"Cleanup: nothing processed — {e}")

    # ---------- actions ----------
    def capture_profile(self):
        s, ed = self.ed.canvas.sel, self.ed
        if s.empty:
            self.status.setText("Select room tone (a pause without speech) on the timeline first."); return
        tracks = s.tracks or tuple(t.id for t in ed.project.tracks)
        for t in ed.project.tracks:
            if t.id not in tracks:
                continue
            for c in t.clips:
                a, b = max(s.a, c.position), min(s.b, c.end)
                if b - a >= int(0.1 * 48000):
                    key = c.raw_source or c.source                  # always the original audio
                    i = c.src_in + (a - c.position)
                    self._set_profile({"key": key, "a": i, "b": i + min(b - a, 3 * 48000)})
                    self.status.setText("Noise profile captured from the selected room tone.")
                    return
        self.status.setText("The selection must cover at least 0.1 s of one clip.")

    def preview(self):
        try:
            _, tg = self.targets()
        except C.CleanupError as e:
            self._warn(e); return
        _, c = tg[0]
        raw, s = c.raw_source or c.source, self.settings()
        sel = self.ed.canvas.sel
        start = c.src_in + max(0, (sel.a if not sel.empty else c.position) - c.position)

        def after(r):
            key, _ = r
            self._ab = {"a": raw, "b": key, "start": start, "frames": self.ed.sources.frames(raw)}
            self.b_ab.blockSignals(True); self.b_ab.setChecked(True); self.b_ab.blockSignals(False)
            self.b_ab.setText("A/B: B (cleaned)")
            self.ed.preview("clean:B", key, self._ab["frames"], start=start)
            self.status.setText("Preview: cleaned (B). " + self._measure_text([(raw, key, c.src_in, c.src_out)]))
        self._run("Cleaning audio (preview)…", lambda: self._render(raw, s), after)

    def _ab_toggled(self, b_on: bool):
        if not self._ab:
            return
        self.b_ab.setText("A/B: B (cleaned)" if b_on else "A/B: A (original)")
        key = self._ab["b"] if b_on else self._ab["a"]
        self.ed.preview("clean:B" if b_on else "clean:A", key, self._ab["frames"], keep_position=True,
                        start=None if self.ed.previewing else self._ab["start"])

    def apply(self):
        s = self.settings()
        try:
            p0, tg = self.targets()
        except C.CleanupError as e:
            self._warn(e); return
        raws = sorted({c.raw_source or c.source for _, c in tg})

        def work():
            return {rk: self._render(rk, s) for rk in raws}

        def after(done):
            p, cur = p0, self.ed.project
            if cur is not self._base:                       # the timeline changed meanwhile: rebuild targets
                p, tg2 = self.targets(project=cur)
                if {c.raw_source or c.source for _, c in tg2} - set(done):
                    self.status.setText("The timeline changed during cleanup; please apply again."); return
            else:
                tg2 = tg
            spec = json.dumps({k: v for k, v in s.items()}, sort_keys=True)
            ids = {c.id for _, c in tg2}
            if not ids:
                self.status.setText("Warning: no clips were processed — select clips or a range first.")
                self.ed.log.emit("Cleanup: no clips were processed.")
                return
            for tid in {t for t, _ in tg2}:
                tr = p.track(tid)
                new = []
                for c in tr.clips:
                    if c.id in ids:
                        rk = c.raw_source or c.source
                        key, path = done[rk]
                        c = replace(c, source=key, raw_source=rk, clean=spec)
                        p = p.with_source(key, path)
                    new.append(c)
                p = p.with_track(tr.with_clips(new))
            self.ed.apply(f"Clean up audio ({C.describe(s)})", p)
            pairs = [(c.raw_source or c.source, done[c.raw_source or c.source][0], c.src_in, c.src_out) for _, c in tg2]
            rk, ck, i0, _ = pairs[0]
            self._ab = {"a": rk, "b": ck, "start": i0, "frames": self.ed.sources.frames(rk)}
            self.b_ab.blockSignals(True); self.b_ab.setChecked(True); self.b_ab.blockSignals(False)
            self.b_ab.setText("A/B: B (cleaned)")
            self.status.setText(f"Applied to {len(ids)} clip(s): {C.describe(s)}. " + self._measure_text(pairs))
        self._base = self.ed.project
        self._run(f"Cleaning {len(tg)} clip(s)…", work, after)

    def reset(self):
        try:
            p, tg = self.targets()
        except C.CleanupError as e:
            self._warn(e); return
        ids = {c.id for _, c in tg if c.raw_source}
        if not ids:
            self.status.setText("These clips already play their original audio."); return
        for tid in {t for t, _ in tg}:
            tr = p.track(tid)
            p = p.with_track(tr.with_clips([replace(c, source=c.raw_source, raw_source="", clean="") if c.id in ids
                                            else c for c in tr.clips]))
        self.ed.apply("Reset cleanup to original", p)
        self.status.setText(f"{len(ids)} clip(s) play their original audio again (Undo restores the cleanup).")

    def save_as_reference(self):
        """Write the cleaned clip (its timeline range) as a 48 kHz / 24-bit WAV and hand it to the consent-based
        New Voice flow. Requires a cleaned clip."""
        try:
            _, tg = self.targets()
        except C.CleanupError as e:
            self._warn(e); return
        cl = [c for _, c in tg if c.raw_source]
        if not cl:
            self.status.setText("Apply cleanup to the clip first; then save it as a voice reference."); return
        c = cl[0]
        x = np.asarray(self.ed.sources.audio(c.source)[c.src_in:c.src_out])
        out = self._clean_folder() / f"{c.raw_source}.{C.settings_key(json.loads(c.clean))}.{c.src_in}-{c.src_out}.ref.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.is_file():
            sf.write(out, x, 48000, subtype="PCM_24")
        self.save_reference(str(out))
