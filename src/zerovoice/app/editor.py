"""Editor controller: owns the Project, undo stack, clipboard, source cache, peaks and player, and connects them to the
timeline view. Every edit is a pure edit_ops call wrapped in a snapshot QUndoCommand, so undo restores the exact
previous project (sample-exact by construction). Slow work (FFmpeg import, peak analysis) runs in the thread pool.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import QObject, QThreadPool, QTimer, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFileDialog, QMessageBox, QVBoxLayout, QLabel

from ..project import edit_ops as E
from ..project.model import Clip, Project, Track, empty_project
from ..project.peaks import Peaks
from ..project.sources import SourceCache, SourceError
from .audio.player import Player, output_devices
from .timeline.view import Selection, TimelineView, fmt_time

AUDIO_FILTER = "Audio (*.wav *.flac *.mp3 *.ogg *.m4a *.aiff *.aif);;All files (*)"


class EditCommand(QUndoCommand):
    def __init__(self, ed: "Editor", text: str, before: Project, after: Project, sel_before, sel_after):
        super().__init__(text)
        self.ed, self.before, self.after, self.sb, self.sa = ed, before, after, sel_before, sel_after

    def redo(self):
        self.ed.set_project(self.after, self.sa)

    def undo(self):
        self.ed.set_project(self.before, self.sb)


class Editor(QObject):
    log = Signal(str)
    selection_text = Signal(str)
    project_changed = Signal()
    _peaks_ready = Signal(str, object)
    _imported = Signal(object)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.sources = SourceCache()
        self._peaks: dict[str, Peaks] = {}
        self._pending: set[str] = set()
        self.project: Project = empty_project()
        self.undo = QUndoStack(self)
        self.clipboard: E.Clipboard | None = None
        self.view = TimelineView(lambda: settings.get("ui/theme"), self.peaks_for)
        self.canvas = self.view.canvas
        self.canvas.set_project(self.project)
        self.player = Player(self.sources.audio, settings.get("audio/device"), settings.get("audio/blocksize"))
        self.play_from = 0
        self.previewing: str | None = None   # tag of the take being auditioned (not the timeline)
        self.timer = QTimer(self, interval=30, timeout=self._tick)
        self._rec_timer = QTimer(self, interval=200, timeout=self._rec_tick)
        self._epoch = 0
        self.last_recording = None
        self.canvas.seek_requested.connect(self.seek)
        self.canvas.scrub.connect(self.scrub)
        self.canvas.track_mix.connect(self.set_track_mix)
        self.canvas.selection_changed.connect(self._sel_changed)
        self._peaks_ready.connect(self._on_peaks)
        self._imported.connect(self._on_imported)
        self._sel_changed(self.canvas.sel)

    # ---------- project state ----------
    def set_project(self, p: Project, sel: Selection | None = None):
        self.project = p
        self.project_changed.emit()
        self.canvas.set_project(p)
        self.player.set_project(p)
        if sel is not None:
            self.canvas.set_selection(sel)

    def apply(self, text: str, new: Project, sel_after: Selection | None = None):
        if new is self.project:
            return
        self.undo.push(EditCommand(self, text, self.project, new, self.canvas.sel, sel_after or self.canvas.sel))

    def _target(self):
        s = self.canvas.sel
        tracks = s.tracks or tuple(t.id for t in self.project.tracks)
        return s, tracks

    def _need_range(self) -> bool:
        if self.canvas.sel.empty:
            self.log.emit("Select a range on the timeline first (drag across the waveform).")
            return False
        return True

    # ---------- edit commands ----------
    def cut(self):
        if self._need_range():
            s, tr = self._target()
            p, self.clipboard = E.cut(self.project, s.a, s.b, tr)
            self.apply("Cut", p, Selection(s.a, s.a, tr))

    def copy(self):
        if self._need_range():
            s, tr = self._target()
            self.clipboard = E.copy(self.project, s.a, s.b, tr)
            self.log.emit(f"Copied {fmt_time(s.b - s.a)}.")

    def paste(self):
        if self.clipboard is None:
            self.log.emit("Nothing to paste.")
            return
        s, tr = self._target()
        p = E.paste(self.project, s.a, self.clipboard, s.tracks or None)
        self.apply("Paste", p, Selection(s.a, s.a + self.clipboard.length, tr))

    def delete(self):
        if self._need_range():
            s, tr = self._target()
            self.apply("Delete", E.delete(self.project, s.a, s.b, tr), Selection(s.a, s.a, tr))

    def split(self):
        s, tr = self._target()
        p = E.split(self.project, s.a, tr)
        if not s.empty:
            p = E.split(p, s.b, tr)
        self.apply("Split", p)

    def trim(self):
        if self._need_range():
            s, tr = self._target()
            self.apply("Trim", E.trim(self.project, s.a, s.b, tr))

    def select_all(self):
        self.canvas.set_selection(Selection(0, max(1, self.project.length), tuple(t.id for t in self.project.tracks)))

    # ---------- transport ----------
    def keys_in_use(self) -> set[str]:
        """Source keys referenced by the timeline or anything in its undo history."""
        projects = [self.project]
        for i in range(self.undo.count()):
            c = self.undo.command(i)
            projects += [getattr(c, a) for a in ("before", "after", "pb", "pa") if hasattr(c, a)]
        return {c.source for p in projects for t in p.tracks for c in t.clips}

    def preview(self, tag: str, key: str, frames: int, keep_position: bool = False, start: int | None = None):
        """Audition one take outside the timeline. keep_position: continue at the same offset (A/B switch);
        start: explicit offset (raw ⇄ mastered comparison)."""
        if start is None:
            start = self.player.position() if (keep_position and self.previewing and self.player.playing) else 0
        p = Project((Track("preview", (Clip(key, 0, frames, 0),)),))
        try:
            self.player.play(p, min(start, max(0, frames - 1)))
        except Exception as e:
            QMessageBox.warning(self.view, "Playback", f"Could not open the audio device:\n{e}")
            return
        self.previewing = tag
        self.timer.start()

    def stop_preview(self):
        if self.previewing:
            self.player.stop()
            self.previewing = None

    def play_pause(self):
        if self.previewing:
            self.stop_preview()
        if self.player.playing:
            self.stop(keep_position=True)
            return
        s = self.canvas.sel
        start, stop_at = (s.a, s.b) if not s.empty else (s.a, None)
        if self.project.length == 0:
            self.log.emit("Nothing to play yet.")
            return
        if start >= self.project.length:
            start = 0
        self._play(start, stop_at)

    def loop(self):
        s = self.canvas.sel
        if s.empty:
            self.log.emit("Select a range to loop.")
            return
        self._play(s.a, None, loop=(s.a, s.b))

    def _play(self, start, stop_at, loop=None):
        try:
            self.player.play(self.project, start, stop_at, loop)
        except Exception as e:
            QMessageBox.warning(self.view, "Playback", f"Could not open the audio device:\n{e}")
            return
        self.play_from = start
        self.timer.start()

    def stop(self, keep_position: bool = False):
        pos = self.player.stop()
        self.timer.stop()
        self.canvas.set_playhead(pos if keep_position else self.play_from, follow=False)
        if keep_position:
            self.canvas.set_selection(Selection(pos, pos, self.canvas.sel.tracks))

    def seek(self, s: int):
        if self.player.playing:
            self._play(s, None, self.player.loop)
        else:
            self.play_from = s
            self.canvas.set_playhead(s, follow=False)

    scrub_pos: int | None = None              # playhead being dragged (shown and timestamped, playback not restarted)

    def scrub(self, s: int, final: bool):
        if final:
            self.scrub_pos = None
            self.seek(s)
            return
        self.scrub_pos = s
        if not self.player.playing:
            self.play_from = s
        self.canvas.set_playhead(s, follow=False)

    def _tick(self):
        if self.scrub_pos is not None:
            return
        if self.previewing:
            if not self.player.playing:
                self.player.stop()
                self.previewing = None
                self.timer.stop()
            return
        if self.player.playing:
            self.canvas.set_playhead(self.player.position())
        else:                         # reached its end: release the device now, not at the next play
            self.timer.stop()
            self.player.stop()
            self.canvas.set_playhead(self.play_from, follow=False)

    def position(self) -> int:
        """Where the playhead is: the audible sample while playing the timeline, else the play cursor."""
        if self.scrub_pos is not None:
            return self.scrub_pos
        if self.player.playing and not self.previewing:
            return self.player.position()
        return self.play_from

    def skip_start(self):
        self.seek(0)
        self.canvas.scroll_to(0)

    def skip_end(self):
        self.seek(self.project.length)
        cv = self.canvas
        cv.scroll_to(max(0, self.project.length - cv.visible_samples * 0.9))

    # ---------- tracks (mixer; undoable) ----------
    def set_track_mix(self, tid: str, changes: dict, final: bool):
        from dataclasses import replace
        tr = self.project.track(tid)
        new = self.project.with_track(replace(tr, **changes))
        if not final:                   # live while dragging: hear and see it, no undo step yet
            self.canvas.set_project(new); self.player.set_project(new)
            return
        if new == self.project:
            self.canvas.set_project(self.project); self.player.set_project(self.project)
            return
        k = next(iter(changes))
        what = {"mute": "Mute" if changes[k] else "Unmute", "solo": "Solo" if changes[k] else "Unsolo",
                "gain_db": "Track Gain", "pan": "Track Pan"}.get(k, "Track")
        self.apply(f"{what} {tr.name}", new)

    def add_track(self):
        n = len(self.project.tracks) + 1
        tr = Track(f"Track {n}")
        from dataclasses import replace
        self.apply("Add Track", replace(self.project, tracks=(*self.project.tracks, tr)))

    def removable_track(self):
        """The selected track if it may be removed (Voice and Recording / Import are fixed)."""
        ids = [t.id for t in self.project.tracks]
        tid = next(iter(self.canvas.sel.tracks), None)
        return tid if tid in ids and ids.index(tid) >= 2 else None

    def remove_track(self):
        tid = self.removable_track()
        if tid is None:
            self.log.emit("Select an added track first (Voice and Recording / Import can't be removed).")
            return
        from dataclasses import replace
        name = self.project.track(tid).name
        self.apply(f"Remove {name}", replace(self.project, tracks=tuple(t for t in self.project.tracks if t.id != tid)),
                   Selection())

    # ---------- view ----------
    def vzoom_in(self):
        self.canvas.vzoom(1.25)

    def vzoom_out(self):
        self.canvas.vzoom(0.8)

    def zoom_in(self):
        self.canvas.zoom(2.0)

    def zoom_out(self):
        self.canvas.zoom(0.5)

    def zoom_fit(self):
        self.canvas.fit()

    def _sel_changed(self, s: Selection):
        self.selection_text.emit(f"Selection  start {fmt_time(s.a)}   end {fmt_time(max(s.a, s.b))}   "
                                 f"length {fmt_time(max(0, s.b - s.a))}    Rate 48000 Hz")

    # ---------- peaks (background) ----------
    def peaks_for(self, key: str):
        pk = self._peaks.get(key)
        if pk is None and key not in self._pending:
            self._pending.add(key)
            QThreadPool.globalInstance().start(lambda: self._peaks_ready.emit(key, Peaks(self.sources.audio(key))))
        return pk

    def _on_peaks(self, key, pk):
        self._peaks[key] = pk
        self._pending.discard(key)
        self.canvas.update()

    # ---------- import (background) ----------
    def import_dialog(self, parent=None):
        paths, _ = QFileDialog.getOpenFileNames(parent, "Import audio", "", AUDIO_FILTER)
        for p in paths:
            self.import_file(p)

    def import_file(self, path: str, track_index: int = 1, position: int | None = None, label: str | None = None):
        """Add a file as a clip (at `position`, else at the end of the track) — background conversion."""
        self.log.emit(f"Importing {Path(path).name}…")
        epoch = self._epoch

        def work():
            try:
                key = self.sources.prepare(path)
                frames = self.sources.frames(key)
                if frames <= 0:
                    raise SourceError(f"{Path(path).name} contains no audio.")
                self._imported.emit((key, path, frames, track_index, None, position, label, epoch))
            except Exception as e:   # any failure is reported in the Log; nothing escapes the worker thread
                self._imported.emit((None, path, 0, track_index, str(e) or type(e).__name__, position, label, epoch))
        QThreadPool.globalInstance().start(work)

    def _on_imported(self, r):
        key, path, frames, ti, err, position, label, epoch = r
        if epoch != self._epoch:      # the project was closed/replaced meanwhile: never add to another project
            self.log.emit(f"{Path(path).name} was not added: its project was closed while it was being prepared "
                          f"(the file is kept: {path}).")
            return
        if err:
            self.log.emit(f"Import failed: {err}")
            return
        tr = self.project.tracks[min(ti, len(self.project.tracks) - 1)]
        if position is not None:          # recordings: never on top of existing audio of that track
            ends = [c.end for c in tr.clips if c.position < position + frames and c.end > position]
            position = max([position, *ends])
        try:
            clip = Clip(key, 0, frames, tr.end if position is None else position, label=label or Path(path).stem)
        except ValueError as e:
            self.log.emit(f"Import failed: {e}")
            return
        self.apply(f"{'Record' if label and label.startswith('Recording') else 'Import'} {Path(path).name}",
                   E.add_clip(self.project, tr.id, clip, str(path)),
                   Selection(clip.position, clip.end, (tr.id,)))
        if label and label.startswith("Recording"):
            self._last_rec_clip = clip.id             # Append Recording continues after this take
            self.recording_placed.emit()
        self.log.emit(f"Imported {Path(path).name} ({fmt_time(frames)}).")
        if self.project.length and len(tr.clips) == 0:
            self.canvas.fit()

    # ---------- device ----------
    def device_dialog(self, parent=None):
        d = QDialog(parent); d.setWindowTitle("Audio device")
        v = QVBoxLayout(d)
        v.addWidget(QLabel("Playback device"))
        combo = QComboBox(); combo.addItem("System default", "")
        for _, label in output_devices():
            combo.addItem(label, label)
        i = combo.findData(self.settings.get("audio/device"))
        combo.setCurrentIndex(max(0, i))
        v.addWidget(combo)
        from .audio.recorder import input_devices
        v.addWidget(QLabel("Recording device"))
        inp = QComboBox(); inp.addItem("System default", "")
        for _, label in input_devices():
            inp.addItem(label, label)
        inp.setCurrentIndex(max(0, inp.findData(self.settings.get("audio/input_device"))))
        v.addWidget(inp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept); bb.rejected.connect(d.reject); v.addWidget(bb)
        if d.exec() == QDialog.Accepted:
            self.settings.set("audio/device", combo.currentData())
            self.player.device_name = combo.currentData()
            self.settings.set("audio/input_device", inp.currentData())
            self.log.emit(f"Playback device: {combo.currentText()} · Recording device: {inp.currentText()}")

    # ---------- recording ----------
    recorder = None
    record_folder = None          # callable -> folder for new recordings (set by the main window)
    record_state = Signal(bool)
    record_paused = Signal(bool)
    cleanup_lost = Signal(int, str)

    def note_cleanup_loss(self, before: Project, after: Project, why: str):
        """6N-B: warn when cleaned clips are replaced by uncleaned audio (regeneration, new takes, Final Studio
        Apply). The cleaned files and the originals stay on disk; apply cleanup again to the new clips."""
        kept = {c.id for t in after.tracks for c in t.clips if c.raw_source}
        lost = sum(1 for t in before.tracks for c in t.clips if c.raw_source and c.id not in kept)
        if lost:
            self.log.emit(f"Warning: {why} replaced {lost} cleaned clip(s) with uncleaned audio — apply Cleanup "
                          "again if needed (originals and cleaned files are kept).")
            self.cleanup_lost.emit(lost, why)
        return lost
    recording_placed = Signal()

    def input_format(self, measure: bool = True):
        """(device index, exclusive plan or None, note). Exclusive mode at the device's verified bit depth."""
        import json
        from .audio.recorder import RecorderError, measure_bits, plan_exclusive, resolve_input
        label = self.settings.get("audio/input_device")
        dev = resolve_input(label)
        if not self.settings.get("audio/input_exclusive"):
            return dev, None, "shared mode (chosen in Recording Studio)"
        if dev is None:
            return dev, None, "shared mode: choose a WASAPI microphone for unprocessed exclusive recording"
        cache = json.loads(self.settings.get("audio/input_bits") or "{}")
        bits = cache.get(label)
        if isinstance(bits, dict):                      # confirmed by a format check or a successful recording
            bits = bits.get("bits")
        if bits is None and measure:
            try:
                bits = measure_bits(dev)
            except Exception as e:                      # busy / muted / not WASAPI
                return dev, None, f"shared mode: exclusive check failed ({e})"
            cache[label] = bits
            self.settings.set("audio/input_bits", json.dumps(cache))
        fmt = plan_exclusive(dev, bits or 16)
        if fmt is None:
            return dev, None, "shared mode: exclusive mode is not available for this device"
        return dev, fmt, f"WASAPI exclusive, {fmt['bits']}-bit verified"

    def pause_recording(self):
        """Pause / resume the running recording (the stream stays open; paused audio is not written)."""
        r = self.recorder
        if r is None or not r.recording:
            return
        r.resume() if r.paused else r.pause()
        self.record_paused.emit(r.paused)
        self.log.emit("Recording paused." if r.paused else "Recording resumed.")

    def append_point(self) -> int | None:
        """Timeline frame right after the last take on the Recording track (the latest recording if it is still
        there, else the clip that ends last); None when the track is empty."""
        clips = self.project.tracks[1].clips
        if not clips:
            return None
        last = getattr(self, "_last_rec_clip", None)
        c = next((c for c in clips if c.id == last), None) or max(clips, key=lambda c: c.end)
        return c.end

    def append_recording(self):
        """Record a new take that starts exactly where the last take ends. The earlier raw file is never touched:
        every take is its own raw file and its own clip."""
        at = self.append_point()
        if at is None or (self.recorder is not None and self.recorder.recording):
            return
        self.seek(at)
        self.record()

    def record(self):
        """Start / stop recording onto the Recording track at the playhead (R)."""
        from .audio.recorder import Recorder, RecorderError, resolve_input
        if self.recorder is None:
            self.recorder = Recorder()
        r = self.recorder
        if r.recording:
            self._stop_recording(sync=False)
            return
        self.stop()
        folder = Path(self.record_folder()) if self.record_folder else Path.cwd()
        path = folder / f"rec_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        dev, fmt, note = self.input_format() if self.settings.get("audio/input_device") else \
            (resolve_input(""), None, "shared mode (system default input)")
        try:
            r.start(path, dev, fmt=fmt)
        except RecorderError as e:
            if fmt is None:
                self.log.emit(str(e))
                self.record_state.emit(False)          # the Record button must not stay pressed
                return
            try:                                      # exclusive refused (mic in use?): shared mode, labelled
                r.start(path, dev)
                note = f"shared mode: exclusive mode refused ({e})"
            except RecorderError as e2:
                self.log.emit(str(e2)); self.record_state.emit(False)
                return
        self.rec_note = note
        self._rec_at = self.play_from
        self._rec_timer.start()
        self.record_state.emit(True)
        self.log.emit(f"Recording at {r.rate} Hz, {r.channels} ch, {note} → {path.name} (press R to stop)")

    def finish_recording(self):
        """Stop a running recording and put it on the timeline NOW (before the project is saved, closed or the app
        exits), so the take is part of this project and covered by the unsaved-changes prompt."""
        if self.recorder is not None and self.recorder.recording:
            self._stop_recording(sync=True)

    def _stop_recording(self, sync: bool):
        from .audio.recorder import RecorderError
        self._rec_timer.stop()
        try:
            res = self.recorder.stop()
        except RecorderError as e:
            self.log.emit(str(e)); self.record_state.emit(False)
            return
        self.last_recording = res                # before record_state: listeners show the finished take
        self.record_state.emit(False)
        drop = f", {res['dropouts']} dropout(s)!" if res["dropouts"] else ", no dropouts"
        clip = f" — CLIPPED ({res['clipped']} samples), record lower" if res["peak"] >= 0.999 else ""
        self.log.emit(f"Recorded {res['frames'] / res['rate']:.1f} s at {res['rate']} Hz{drop}, "
                      f"peak {20 * np.log10(max(res['peak'], 1e-6)):.1f} dBFS{clip}")
        self.last_recording = res
        label = f"Recording {Path(res['path']).stem[4:]}"
        if not sync:
            self.import_file(res["path"], 1, self._rec_at, label=label)
            return
        try:
            key = self.sources.prepare(res["path"])
            self._on_imported((key, res["path"], self.sources.frames(key), 1, None, self._rec_at, label, self._epoch))
        except Exception as e:
            self.log.emit(f"Recording kept at {res['path']} but could not be added to the timeline: {e}")

    def new_epoch(self):
        """The project is being closed/replaced: imports still in progress must not land in the next one."""
        self._epoch += 1

    def _rec_tick(self):
        r = self.recorder
        if r and r.recording:
            self.selection_text.emit(f"● REC {r.elapsed():5.1f} s   level {20 * np.log10(max(self.rec_level, 1e-6)):5.1f} dBFS")

    rec_level = 0.0        # latest input peak, read by the transport meter (the only reader of Recorder.level())

    def input_level(self) -> float:
        r = self.recorder
        self.rec_level = r.level() if r is not None and r.recording else 0.0
        return self.rec_level

    def shutdown(self):
        if self.recorder and self.recorder.recording:
            try:
                self.recorder.stop()        # keep what was recorded; never lose a take on exit
            except Exception:
                pass
        self.timer.stop()
        self.player.stop()
