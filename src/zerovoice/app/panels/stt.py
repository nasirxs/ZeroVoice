"""Speech-to-Text Studio (Phase 6Q): transcribe files, videos, recordings, clips, ranges or the whole timeline with the
existing Faster Whisper worker job, edit the transcript, play along, and export (TXT, SRT, VTT, CSV, JSON).

Originals are only read: audio for Whisper is extracted with FFmpeg into <cache>\\stt.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from ... import metadata as M
from ... import stt
from zerovoice.paths import CACHE as _CACHE

CACHE = _CACHE / "stt"
SOURCES = (("file", "Audio or video file…"), ("recording", "Last microphone recording"), ("clip", "Selected clip(s)"),
           ("range", "Selected timeline range"), ("timeline", "Whole timeline (assembled narration)"))
MEDIA = "Audio / video (*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.opus *.wma *.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)"
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def lang_name(code: str) -> str:
    if code == "haw":
        return "Hawaiian"
    if code == "jw":
        code = "jv"
    if code == "yue":
        return "Cantonese"
    loc = QLocale(code)
    n = QLocale.languageToString(loc.language())
    return n if loc.language() != QLocale.Language.C else code


def ask_script(parent) -> str | None:
    """The Script Editor already has text: 'replace', 'append' or None (cancel)."""
    mb = QMessageBox(QMessageBox.Question, "Send to Script", "The Script Editor already contains text.", parent=parent)
    rep = mb.addButton("Replace script", QMessageBox.DestructiveRole)
    app = mb.addButton("Append", QMessageBox.AcceptRole)
    mb.addButton(QMessageBox.Cancel)
    mb.exec()
    return "replace" if mb.clickedButton() is rep else "append" if mb.clickedButton() is app else None


def extract(src: Path, out: Path) -> Path:
    """16 kHz mono WAV for Whisper via FFmpeg (audio or the audio stream of a video). The source is only read."""
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.wav")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True, creationflags=_NOWIN)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError((r.stderr.strip().splitlines() or ["FFmpeg could not read the file"])[-1])
    tmp.replace(out)
    return out


class _Edit(QUndoCommand):
    def __init__(self, panel, changes: list[tuple[int, str, str]], label: str):
        super().__init__(label)
        self.p, self.changes = panel, changes

    def _set(self, new: bool):
        for i, old, txt in self.changes:
            self.p.tr["sentences"][i]["text"] = txt if new else old
        self.p._fill(); self.p.changed.emit()

    def redo(self):
        self._set(True)

    def undo(self):
        self._set(False)


class ExportDialog(QDialog):
    def __init__(self, parent, name: str, production_id: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Export Transcript")
        f = QFormLayout(self)
        self.name = QLineEdit(name); f.addRow("File name", self.name)
        self.pid = QLineEdit(production_id); self.pid.setPlaceholderText("Optional (for automated video production)")
        f.addRow("Production ID", self.pid)
        self.fmt = {}
        row = QHBoxLayout()
        for k in stt.FORMATS:
            self.fmt[k] = QCheckBox(k.upper().replace("VTT", "WebVTT")); self.fmt[k].setChecked(k in ("txt", "srt"))
            row.addWidget(self.fmt[k])
        f.addRow("Formats", row)
        self.stamps = QCheckBox("Timestamps in TXT"); f.addRow("", self.stamps)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)

    def options(self) -> dict | None:
        if self.exec() != QDialog.Accepted:
            return None
        return {"name": self.name.text().strip(), "production_id": self.pid.text().strip(),
                "formats": [k for k, c in self.fmt.items() if c.isChecked()], "txt_timestamps": self.stamps.isChecked()}


class SpeechToTextPanel(QWidget):
    changed = Signal()
    _ready = Signal(object)                   # background preparation finished (dict or Exception)

    def __init__(self, win):
        super().__init__()
        self.win, self.ed = win, win.editor
        self.items: list[dict] = []           # transcripts saved with the project
        self.tr: dict | None = None
        self.file: str | None = None
        self.job = None                       # {"jid", "src", "settings", "project", "clock", "first"}
        self.undo = QUndoStack(self)
        self._filling = False
        v = QVBoxLayout(self)
        g = QGridLayout(); v.addLayout(g)
        self.source = QComboBox()
        for k, t in SOURCES:
            self.source.addItem(t, k)
        self.choose = QPushButton("Choose…"); self.choose.clicked.connect(self.choose_file)
        g.addWidget(QLabel("Source"), 0, 0); g.addWidget(self.source, 0, 1); g.addWidget(self.choose, 0, 2)
        self.file_label = QLabel(""); self.file_label.setWordWrap(True); g.addWidget(self.file_label, 1, 1, 1, 2)
        self.lang = QComboBox(); self.lang.addItem("Auto-detect", "auto")
        self.lang.addItem("English", "en"); self.lang.addItem("Urdu", "ur")
        for name, c in sorted((lang_name(c), c) for c in stt.LANGS if c not in ("en", "ur")):
            self.lang.addItem(f"{name} ({c})", c)
        self.task = QComboBox(); self.task.addItem("Transcribe (original language)", "transcribe")
        self.task.addItem("Translate to English", "translate")
        self.quality = QComboBox(); self.quality.addItem("Accurate", 5); self.quality.addItem("Fast", 1)
        self.device = QComboBox(); self.device.addItem("Automatic (GPU, CPU if needed)", "auto")
        self.device.addItem("GPU only", "cuda"); self.device.addItem("CPU (slower)", "cpu")
        self.words = QCheckBox("Word timestamps"); self.words.setChecked(True)
        self.vad = QCheckBox("Skip silence")
        self.vad.setToolTip("Silence detection: long pauses and noise-only parts are not transcribed.")
        for r, (lbl, w) in enumerate((("Language", self.lang), ("Mode", self.task), ("Quality", self.quality),
                                      ("Processor", self.device)), 2):
            g.addWidget(QLabel(lbl), r, 0); g.addWidget(w, r, 1, 1, 2)
        h = QHBoxLayout(); h.addWidget(self.words); h.addWidget(self.vad); h.addStretch(); g.addLayout(h, 6, 1, 1, 2)
        h = QHBoxLayout(); v.addLayout(h)
        self.go = QPushButton("Transcribe"); self.go.setDefault(True); self.go.clicked.connect(self.start)
        self.go.setToolTip("Transcribe the chosen source with Faster Whisper (offline)")
        self.choose.setToolTip("Choose an audio or video file (the original is only read)")
        self.quality.setToolTip("Accurate: beam search 5 (best). Fast: greedy decoding (quicker, slightly less accurate)")
        self.device.setToolTip("Automatic uses the GPU and falls back to the CPU when no GPU is available")
        self.task.setToolTip("Translate produces English text from speech in any supported language")
        self.cancel_btn = QPushButton("Cancel"); self.cancel_btn.setEnabled(False); self.cancel_btn.clicked.connect(self.cancel)
        h.addWidget(self.go); h.addWidget(self.cancel_btn)
        self.bar = QProgressBar(); self.bar.setVisible(False); h.addWidget(self.bar, 1)
        self.status = QLabel(""); self.status.setWordWrap(True); v.addWidget(self.status)
        # transcript editor
        h = QHBoxLayout(); v.addLayout(h)
        self.saved = QComboBox(); self.saved.currentIndexChanged.connect(self._pick)
        h.addWidget(QLabel("Transcript")); h.addWidget(self.saved, 1)
        self.play_btn = QPushButton("Play"); self.play_btn.clicked.connect(self.play_toggle); h.addWidget(self.play_btn)
        self.play_btn.setToolTip("Play from the selected sentence (click a sentence while playing to jump)")
        self.saved.setToolTip("Transcripts saved with this project")
        h = QHBoxLayout(); v.addLayout(h)
        self.find = QLineEdit(); self.find.setPlaceholderText("Find"); self.repl = QLineEdit()
        self.repl.setPlaceholderText("Replace with")
        b_find, b_rep = QPushButton("Find next"), QPushButton("Replace all")
        b_find.clicked.connect(self.find_next); b_rep.clicked.connect(self.replace_all)
        self.undo_btn, self.redo_btn = QPushButton("Undo"), QPushButton("Redo")
        self.undo_btn.clicked.connect(self.undo.undo); self.redo_btn.clicked.connect(self.undo.redo)
        self.undo.canUndoChanged.connect(self.undo_btn.setEnabled); self.undo.canRedoChanged.connect(self.redo_btn.setEnabled)
        self.undo_btn.setEnabled(False); self.redo_btn.setEnabled(False)
        h.addWidget(self.find, 1); h.addWidget(b_find); h.addWidget(self.undo_btn); h.addWidget(self.redo_btn)
        h = QHBoxLayout(); v.addLayout(h)                 # 6K-B: search and replace each get a usable width
        h.addWidget(self.repl, 1); h.addWidget(b_rep)
        b_find.setToolTip("Select the next sentence containing the text (not case-sensitive)")
        b_rep.setToolTip("Replace in every sentence (one Undo step)")
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Start", "End", "Text"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setWordWrap(True); self.table.setMinimumHeight(140)
        self.table.itemChanged.connect(self._edited)
        self.table.cellClicked.connect(lambda r, c: self.seek_row(r))
        v.addWidget(self.table, 1)
        self.info = QLabel(""); self.info.setWordWrap(True); v.addWidget(self.info)
        g2 = QGridLayout(); v.addLayout(g2)              # 2 x 2: fits a narrow panel (6K-B)
        for n, (t, f, tip) in enumerate((
                ("Copy all", self.copy_all, "Copy the whole transcript"),
                ("Copy selected", self.copy_selected, "Copy the selected sentences"),
                ("Send to Script", self.send_to_script, "Put the transcript in the Script Editor (asks before replacing)"),
                ("Export…", self.export, "TXT, SRT, WebVTT, CSV or JSON with your own file name"))):
            b = QPushButton(t); b.clicked.connect(f); b.setToolTip(tip); g2.addWidget(b, n // 2, n % 2)
        for c in self.findChildren(QComboBox):           # 6K-B: long entries never force the panel wider
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); c.setMinimumContentsLength(12)
        self._ready.connect(self._prepared)
        self.tick = QTimer(self, interval=500); self.tick.timeout.connect(self._tick)
        self.follow = QTimer(self, interval=150); self.follow.timeout.connect(self._follow); self.follow.start()
        self.ed.project_changed.connect(self._check_stale)
        self.win.bridge.event.connect(self._event)
        self.source.currentIndexChanged.connect(self._source_changed); self._source_changed()

    # ---------------- sources
    def _source_changed(self, *_):
        k = self.source.currentData()
        self.choose.setVisible(k == "file")
        rec = getattr(self.ed, "last_recording", None)
        if k == "file":
            self.file_label.setText(self.file or "No file chosen.")
        elif k == "recording":
            self.file_label.setText(Path(rec["path"]).name if rec else "No recording yet.")
        else:
            self.file_label.setText("")

    def choose_file(self):
        d = self.win.settings.get("paths/last_project_dir") or self.win.settings.get("paths/projects")
        f, _ = QFileDialog.getOpenFileName(self, "Choose audio or video", str(d), MEDIA)
        if f:
            self.file = f; self.source.setCurrentIndex(0); self._source_changed()

    def settings(self) -> dict:
        return stt.settings_of(language=self.lang.currentData(), task=self.task.currentData(),
                               words=self.words.isChecked(), vad=self.vad.isChecked(),
                               beam=self.quality.currentData(), device=self.device.currentData())

    def _range(self, kind):
        p, sel = self.ed.project, self.ed.canvas.sel
        if kind == "timeline":
            return p, 0, p.length
        if kind == "range":
            return (p, sel.a, sel.b) if not sel.empty else None
        ids = set(sel.tracks) or {t.id for t in p.tracks}
        a, b = (sel.a, sel.b) if not sel.empty else (sel.a, sel.a + 1)
        tracks = tuple(dataclasses.replace(t, clips=tuple(c for c in t.clips if c.position < b and c.end > a))
                       for t in p.tracks if t.id in ids)
        clips = [c for t in tracks for c in t.clips]
        if not clips:
            return None
        return dataclasses.replace(p, tracks=tuple(t for t in tracks if t.clips)), min(c.position for c in clips), \
            max(c.end for c in clips)

    def describe(self) -> dict | None:
        """What to transcribe (GUI thread). None + a message when nothing suitable is chosen."""
        k = self.source.currentData()
        if k in ("file", "recording"):
            rec = getattr(self.ed, "last_recording", None)
            path = self.file if k == "file" else rec and rec["path"]
            if not path or not Path(path).is_file():
                QMessageBox.information(self, "Speech to Text", "Choose an audio or video file first." if k == "file"
                                        else "Record something with the microphone first.")
                return None
            return {"kind": k, "path": str(path)}
        r = self._range(k)
        if not r or r[2] <= r[1]:
            QMessageBox.information(self, "Speech to Text", {"clip": "Select a clip (or a range over clips) first.",
                                                             "range": "Select a timeline range first."}.get(
                k, "The timeline is empty."))
            return None
        p, a, b = r
        return {"kind": k, "project": p, "a": a, "b": b, "fingerprint": stt.timeline_fingerprint(p, a, b),
                "clip_ids": [c.id for t in p.tracks for c in t.clips] if k == "clip" else None}

    def prepare(self, d: dict) -> dict:
        """Background: audio for Whisper + playback key + fingerprint. Never writes next to the source."""
        if d["kind"] in ("file", "recording"):
            src = Path(d["path"]); st = src.stat()
            fp = "sha256:" + M.file_sha256(src)
            wav = extract(src, CACHE / "input" / f"{fp[7:31]}.wav")
            key = self.ed.sources.prepare(src)
            return {"kind": d["kind"], "path": str(src), "fingerprint": fp, "wav": str(wav), "key": key,
                    "frames": self.ed.sources.frames(key), "offset": 0, "size": st.st_size, "mtime": st.st_mtime}
        from ..production import write_mix
        wav = CACHE / "input" / f"{d['fingerprint'][3:27]}.wav"
        if not wav.is_file():
            write_mix(d["project"], self.ed.sources.audio, d["a"], d["b"], wav)
        return {"kind": d["kind"], "fingerprint": d["fingerprint"], "wav": str(wav), "offset": d["a"],
                "frames": d["b"] - d["a"], "clip_ids": d.get("clip_ids")}

    # ---------------- transcription
    def start(self):
        if self.job:
            return
        d = self.describe()
        if not d:
            return
        st = self.settings()
        self.job = {"jid": None, "settings": st, "project": d.get("project"), "clock": QElapsedTimer(), "first": None,
                    "cancel": False}
        self.job["clock"].start()
        self._busy(True, "Preparing the audio…")

        def run():
            try:
                res = self.prepare(d)
            except Exception as e:                       # noqa: BLE001 - shown to the user
                res = e
            self._ready.emit(res)
        threading.Thread(target=run, daemon=True).start()

    def _prepared(self, src):
        j = self.job
        if not j or j["cancel"]:
            return
        if isinstance(src, Exception):
            self._busy(False, f"Could not read the audio: {src}")
            self.job = None
            return
        j["src"] = src
        key = stt.cache_key(src["fingerprint"], j["settings"])
        hit = stt.cache_load(CACHE / "results", key)
        if hit:                                          # same audio + same settings: reuse, no GPU work
            self._finish(hit, reused=True)
            return
        if not self.win.bridge.ready:
            self._busy(False, "The engine is still starting; try again in a moment.")
            self.job = None
            return
        s = j["settings"]
        j["key"] = key
        j["jid"] = self.win.bridge.submit("transcribe", audio=src["wav"], out_dir=str(CACHE / "asr"),
                                          language=s["language"], task=s["task"], words=s["words"], vad=s["vad"],
                                          beam=s["beam"], device=s["device"])
        if j["jid"] is None:
            self._busy(False, "The engine is not ready.")
            self.job = None
            return
        self._busy(True, "Loading Faster Whisper…")

    def _event(self, e: dict):
        j = self.job
        if not j or e.get("id") != j.get("jid"):
            return
        t = e.get("type")
        if t == "progress" and e.get("total"):
            if j["first"] is None:
                j["first"] = (j["clock"].elapsed(), 0.0)
            j["pos"] = (float(e["done"]), float(e["total"]))
            self._tick()
        elif t in ("result", "error", "cancelled"):
            if t != "result":
                self._busy(False, "Transcription cancelled; nothing was saved." if t == "cancelled"
                           else f"Transcription failed: {e.get('error')}")
                self.job = None
                return
            asr = e.get("result") or {}
            src = j["src"]
            tr = stt.from_asr(asr, {k: v for k, v in src.items() if k != "wav"}, j["settings"],
                              name=Path(src["path"]).stem if src.get("path") else self._default_name(src["kind"]))
            stt.cache_save(CACHE / "results", j["key"], tr)
            if src["kind"] == "timeline" and j["settings"]["task"] == "transcribe" and asr.get("words"):
                self.win._transcript = {"project": j["project"], "asr": {**asr, "timeline": True}}   # 6J-A reuse
            self._finish(tr)

    def _default_name(self, kind) -> str:
        base = self.win._default_name() if hasattr(self.win, "_default_name") else "Transcript"
        return {"timeline": base, "range": f"{base} (range)", "clip": f"{base} (clip)"}.get(kind, base)

    def _finish(self, tr: dict, reused: bool = False):
        tr = json.loads(json.dumps(tr))                   # own copy (the cache stays as measured)
        if reused:
            tr["id"] = stt.from_asr({}, tr["source"], tr["settings"])["id"]
        n = stt.stats(tr)
        self.job = None
        self._busy(False, ("Reused an earlier transcription of the same audio and settings. " if reused else "") +
                   f"{n['sentences']} sentences, {n['words']} words, language {lang_name(tr.get('language') or '')}"
                   + (" → English" if tr.get("task") == "translate" else "") + (
                       f" · processed on {tr['device'].upper()}" if tr.get("device") else ""))
        if not n["sentences"]:
            self.status.setText(self.status.text() + " — no speech was recognised.")
        self.items.append(tr)
        self._refresh_saved(len(self.items) - 1)
        self.changed.emit()

    def cancel(self):
        j = self.job
        if not j:
            return
        j["cancel"] = True
        if j.get("jid"):
            self.win.bridge.cancel(j["jid"])
        self.job = None
        self._busy(False, "Transcription cancelled; nothing was saved.")

    def _meter(self, text):
        if hasattr(self.win, "_busy_meter"):                # 6K-B: the global progress indicator too
            self.win._busy_meter(bool(text), f"Speech to Text: {text}" if text else "")

    def _busy(self, on: bool, text: str):
        self.go.setEnabled(not on); self.cancel_btn.setEnabled(on); self.bar.setVisible(on)
        self._meter(text if on else None)
        if on:
            self.bar.setRange(0, 0)
            self.tick.start()
        else:
            self.tick.stop()
        self.status.setText(text)

    def _tick(self):
        j = self.job
        if not j:
            return
        el = j["clock"].elapsed() / 1000
        if not j.get("jid"):
            self.status.setText(f"Preparing the audio… {el:.0f} s")
            return
        if not j.get("pos"):
            self.status.setText(f"Loading Faster Whisper… {el:.0f} s elapsed")
            return
        done, total = j["pos"]
        frac = min(1.0, done / total) if total else 0.0
        self.bar.setRange(0, 1000); self.bar.setValue(round(frac * 1000))
        txt = f"Transcribing… {frac:.0%} · {el:.0f} s elapsed"
        run = el - j["first"][0] / 1000
        if frac >= 0.05 and run >= 3:                     # ETA only once the measured rate is meaningful
            txt += f" · about {max(0.0, run / frac * (1 - frac)):.0f} s left"
        self.status.setText(txt)
        self._meter(txt)

    # ---------------- transcripts (saved with the project)
    def state(self) -> list[dict]:
        return self.items

    def load(self, items: list | None):
        self.items = [t for t in items or [] if isinstance(t, dict) and t.get("schema") == stt.SCHEMA]
        self.tr = None
        self._refresh_saved(len(self.items) - 1)

    def _refresh_saved(self, i: int):
        self.saved.blockSignals(True); self.saved.clear()
        for t in self.items:
            self.saved.addItem(f"{t['name']} · {t['created'][:16].replace('T', ' ')}")
        self.saved.blockSignals(False)
        if i >= 0:
            self.saved.setCurrentIndex(i)
        self._pick()

    def _pick(self, *_):
        i = self.saved.currentIndex()
        self.tr = self.items[i] if 0 <= i < len(self.items) else None
        self.undo.clear()
        self._fill(); self._check_stale()

    def _fill(self):
        self._filling = True
        rows = self.tr["sentences"] if self.tr else []
        self.table.setRowCount(len(rows))
        for r, s in enumerate(rows):
            for c, val in enumerate((M._ts(round(s["start"] * stt.SR), stt.SR, "."),
                                     M._ts(round(s["end"] * stt.SR), stt.SR, "."), s["text"])):
                it = self.table.item(r, c) or QTableWidgetItem()
                it.setText(val)
                it.setFlags(it.flags() | Qt.ItemIsEditable if c == 2 else it.flags() & ~Qt.ItemIsEditable)
                if c == 2:
                    f = QFont(it.font()); f.setItalic(stt.edited(s)); it.setFont(f)
                    it.setToolTip(f"Edited. Measured text: {s['measured']}" if stt.edited(s) else
                                  "Measured by Faster Whisper")
                self.table.setItem(r, c, it)
        self.table.resizeRowsToContents()
        self._filling = False
        self._info()

    def _info(self):
        if not self.tr:
            self.info.setText("")
            return
        n = stt.stats(self.tr)
        m, s = divmod(n["duration"] or 0, 60)
        self.info.setText(f"{n['words']} words · {n['sentences']} sentences · audio {int(m)}:{s:04.1f}"
                          + (f" · {n['edited']} edited (times stay measured)" if n["edited"] else "")
                          + (" · ⚠ The audio changed since this transcription: timestamps may be wrong. Transcribe again."
                             if self.tr.get("_stale") else ""))

    def _check_stale(self, *_):
        if not self.tr:
            return
        src = self.tr["source"]
        if src["kind"] in ("file", "recording"):
            p = Path(src.get("path") or "")
            try:
                st = p.stat()
                fp = src["fingerprint"] if (st.st_size, st.st_mtime) == (src.get("size"), src.get("mtime")) \
                    else "sha256:" + M.file_sha256(p)
            except OSError:
                fp = None
        else:
            p = self.ed.project
            if src["kind"] == "clip":
                ids = set(src.get("clip_ids") or [])
                tracks = tuple(dataclasses.replace(t, clips=tuple(c for c in t.clips if c.id in ids))
                               for t in p.tracks)
                p = dataclasses.replace(p, tracks=tuple(t for t in tracks if t.clips))
            fp = stt.timeline_fingerprint(p, src["offset"], src["offset"] + src["frames"])
        stale = stt.is_stale(self.tr, fp)
        self.tr.pop("_stale", None)
        if stale:
            self.tr["_stale"] = True
        self._info()

    # ---------------- editing
    def _edited(self, it: QTableWidgetItem):
        if self._filling or not self.tr or it.column() != 2:
            return
        i = it.row(); old = self.tr["sentences"][i]["text"]
        if it.text() != old:
            self.undo.push(_Edit(self, [(i, old, it.text())], "Edit sentence"))

    def find_next(self):
        q = self.find.text().strip().lower()
        if not q or not self.tr:
            return
        rows = self.tr["sentences"]; cur = self.table.currentRow()
        for k in range(1, len(rows) + 1):
            i = (cur + k) % len(rows)
            if q in rows[i]["text"].lower():
                self.table.selectRow(i)
                return
        self.status.setText(f"“{self.find.text()}” was not found.")

    def replace_all(self):
        q = self.find.text()
        if not q or not self.tr:
            return
        import re
        rx = re.compile(re.escape(q), re.IGNORECASE)
        ch = [(i, s["text"], rx.sub(lambda m: self.repl.text(), s["text"]))
              for i, s in enumerate(self.tr["sentences"]) if rx.search(s["text"])]
        if ch:
            self.undo.push(_Edit(self, ch, "Replace all"))
        self.status.setText(f"Replaced in {len(ch)} sentence(s).")

    def copy_all(self):
        if self.tr:
            QApplication.clipboard().setText(stt.text_of(self.tr))

    def copy_selected(self):
        if self.tr:
            rows = sorted({i.row() for i in self.table.selectedIndexes()})
            QApplication.clipboard().setText("\n".join(self.tr["sentences"][r]["text"] for r in rows))

    def send_to_script(self):
        if not self.tr:
            return
        text = stt.text_of(self.tr)
        if not text.strip():
            QMessageBox.information(self, "Send to Script", stt.EMPTY.replace("exported", "sent"))
            return
        cur = self.win.script.toPlainText()
        mode = ask_script(self) if cur.strip() else "replace"
        if not mode:
            return
        self.win.script.setPlainText(text if mode == "replace" else cur.rstrip() + "\n\n" + text)
        self.win._log(f"Transcript {'sent to' if mode == 'replace' else 'appended to'} the Script Editor.")

    def export(self):
        if not self.tr:
            return
        if not stt.text_of(self.tr).strip():
            QMessageBox.warning(self, "Export Transcript", stt.EMPTY)
            return
        o = ExportDialog(self, M.safe_filename(self.tr["name"]), getattr(self.win, "production_id", "")).options()
        if not o or not o["formats"]:
            return
        d = Path(self.win.settings.get("paths/last_project_dir") or self.win.settings.get("paths/projects"))
        f, _ = QFileDialog.getSaveFileName(self, "Export transcript as", str(d / M.safe_filename(o["name"])),
                                           "All files (*)")
        if not f:
            return
        base = Path(f)
        for k in stt.FORMATS:
            if base.name.lower().endswith("." + k):
                base = base.with_name(base.name[: -len(k) - 1]); break
        base = base.with_name(M.safe_filename(base.name))
        from ..dialogs import confirm_targets
        if not confirm_targets(self, stt.targets(base, o["formats"])):
            return
        if o["production_id"] and hasattr(self.win, "set_production_id"):
            self.win.set_production_id(o["production_id"])
        try:
            files = stt.export(self.tr, base, o["formats"], o["txt_timestamps"], o["production_id"])
        except (stt.TranscriptError, OSError) as e:
            QMessageBox.warning(self, "Export Transcript", str(e))
            return
        self.win._log("Transcript exported: " + ", ".join(p.name for p in files))
        self.status.setText(f"Exported {len(files)} file(s) to {base.parent}")

    # ---------------- playback
    def _pos_of(self, t: float) -> int:
        return round(t * stt.SR)

    def _row_time(self, r: int) -> float:
        return self.tr["sentences"][r]["start"] if self.tr and 0 <= r < len(self.tr["sentences"]) else 0.0

    def seek_row(self, r: int):
        if not self.tr or self._filling:
            return
        t = self._row_time(r)
        if self.ed.player.playing:
            self.play_from(t)
        elif self.tr["source"]["kind"] not in ("file", "recording"):
            self.ed.seek(self.tr["source"]["offset"] + self._pos_of(t))

    def play_toggle(self):
        if self.ed.player.playing:
            if self.ed.previewing:
                self.ed.stop_preview()
            else:
                self.ed.stop(keep_position=True)
            return
        if self.tr:
            self.play_from(self._row_time(max(0, self.table.currentRow())))

    def play_from(self, t: float):
        src = self.tr["source"]
        if src["kind"] in ("file", "recording"):
            key = src.get("key")
            if not key or not self.ed.sources.path(key).is_file():
                if not Path(src.get("path") or "").is_file():
                    QMessageBox.information(self, "Play", "The original audio file is no longer available.")
                    return
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    src["key"] = key = self.ed.sources.prepare(src["path"])
                    src["frames"] = self.ed.sources.frames(key)
                finally:
                    QApplication.restoreOverrideCursor()
            self.ed.preview("stt", key, src["frames"], start=self._pos_of(t))
        else:
            self.ed.stop_preview()
            self.ed._play(src["offset"] + self._pos_of(t), None)

    def _follow(self):
        """Highlight the sentence being played."""
        if not self.tr or not self.ed.player.playing:
            return
        src = self.tr["source"]
        if src["kind"] in ("file", "recording"):
            if self.ed.previewing != "stt":
                return
            t = self.ed.player.position() / stt.SR
        else:
            if self.ed.previewing:
                return
            t = (self.ed.player.position() - src["offset"]) / stt.SR
        i = stt.at(self.tr, t)
        if i >= 0 and i != self.table.currentRow():
            self._filling = True
            self.table.selectRow(i)
            self.table.scrollToItem(self.table.item(i, 2))
            self._filling = False
