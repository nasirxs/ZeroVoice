"""Phase 6J-A UI: Export Subtitles / Export Timeline Metadata (File menu and the Export Audio dialog).

Metadata is written next to the exported audio and describes THAT file (fingerprint, rate, frames). Without a
matching export it can be written for the timeline alone (clearly marked). The optional final-audio transcription
reuses the worker's `inspect_file` job (Whisper); nothing is regenerated.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QSpinBox, QVBoxLayout)

from .. import metadata as M
from .generation import play_of

LOSSY = {"mp3", "aac", "m4a", "ogg", "opus"}


def gather(gen, project) -> tuple[dict, dict, dict]:
    """(info, key_map, kinds) from the generation record, the loaded takes and the project sources."""
    info = dict(gen.info or {})
    folder = Path(info.get("project") or ".")
    km = {}
    for u in info.get("units") or []:
        for t in u.get("takes") or []:
            for w in {t["wav"], play_of(t)}:
                m = gen.media.get(w)
                if not m:
                    continue
                km[m["key"]] = {"unit": u["index"], "take": t["id"], "processed": w != t["wav"],
                                "frames": m["frames"], "native_s": m["native_len"] / max(1, m["native_sr"]),
                                "asr": str(folder / "asr" / (Path(t["wav"]).name + ".asr.json"))}
    kinds = {key: M.source_kind(path) for key, path in project.sources if key not in km}
    return info, km, kinds


def stale_sections(project) -> dict:
    """Sections whose source project file changed after it was added (re-add or Replace to update)."""
    import json
    from ..project.sections import _sha
    out = {}
    for s in project.sections:
        o = (json.loads(s.meta) if s.meta else {}).get("origin") or {}
        p = Path(o.get("path") or "")
        if o.get("sha256") and o.get("path") and p.is_file() and _sha(p) != o["sha256"]:
            out[s.id] = f"its project {p.name} changed after it was added; use Replace from Project to update."
    return out


class MetadataDialog(QDialog):
    def __init__(self, parent, production_id: str, formats=M.FORMATS, settings=None, audio_note: str = "",
                 name: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Subtitles and Timeline Metadata")
        self.settings = settings
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(name or ""); self.name.setVisible(name is not None); self._named = name is not None
        self.name.setToolTip("Used for every file: .srt, .vtt, .txt, .csv, .json, .chapters.txt (any name).")
        if name is not None:
            f.addRow("File name", self.name)
        self.pid = QLineEdit(production_id)
        self.pid.setPlaceholderText("Optional — e.g. VIDEO_003_S01 (for automated video production)")
        self.key = QLabel(); self.key.setStyleSheet("color: gray;")
        self.pid.textChanged.connect(self._key)
        self.name.textChanged.connect(self._key)
        f.addRow("Production ID", self.pid); f.addRow("", self.key)
        row = QHBoxLayout()
        self.fmt = {}
        for k, label in (("srt", "SRT"), ("vtt", "WebVTT"), ("csv", "CSV"), ("json", "JSON"), ("txt", "TXT"),
                         ("chapters", "YouTube chapters")):
            self.fmt[k] = QCheckBox(label); self.fmt[k].setChecked(k in formats); row.addWidget(self.fmt[k])
        row.addStretch(1)
        f.addRow("Formats", row)
        g = lambda k, d: settings.get(k) if settings and settings.get(k) else d  # noqa: E731
        self.chars = QSpinBox(); self.chars.setRange(20, 80); self.chars.setValue(int(g("subtitles/max_chars", 42)))
        self.lines = QSpinBox(); self.lines.setRange(1, 3); self.lines.setValue(int(g("subtitles/max_lines", 2)))
        self.dur = QDoubleSpinBox(); self.dur.setRange(1.0, 15.0); self.dur.setSingleStep(0.5); self.dur.setSuffix(" s")
        self.dur.setValue(float(g("subtitles/max_duration", 6.0)))
        f.addRow("Characters per line", self.chars); f.addRow("Lines per subtitle", self.lines)
        f.addRow("Longest subtitle", self.dur)
        v.addLayout(f)
        self.asr = QCheckBox("Transcribe the final audio (Faster Whisper) where text or word timings are missing")
        self.asr.setToolTip("Optional. Uses the existing inspector on the exported file; nothing is regenerated.")
        v.addWidget(self.asr)
        if audio_note:
            n = QLabel(audio_note); n.setWordWrap(True); v.addWidget(n)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok); bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._default = name or (parent._default_name() if hasattr(parent, "_default_name") else "")
        self._key()

    def _key(self, *_):
        src = self.pid.text().strip() or self.name.text().strip() or self._default if hasattr(self, "_default") else ""
        self.key.setText(f"Automation key in the JSON: {M.safe_key(src)}" if src else "")

    def _ok(self):
        if not any(c.isChecked() for c in self.fmt.values()):
            QMessageBox.warning(self, "Formats", "Choose at least one format.")
            return
        if self.settings:
            self.settings.set("subtitles/max_chars", self.chars.value())
            self.settings.set("subtitles/max_lines", self.lines.value())
            self.settings.set("subtitles/max_duration", self.dur.value())
        self.accept()

    def options(self) -> dict:
        return {"production_id": self.pid.text().strip(), "name": self.name.text().strip() if self._named else None,
                "formats": [k for k, c in self.fmt.items() if c.isChecked()],
                "max_chars": self.chars.value(), "max_lines": self.lines.value(), "max_dur": self.dur.value(),
                "transcribe": self.asr.isChecked()}


class MetadataExporter(QObject):
    """Background writing (hash + silence scan stream the file) and the optional Whisper pass."""
    done = Signal(object)          # {"files": [...], "warnings": [...]} or {"error": str}
    _finished = Signal(object)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._finished.connect(self._on_finished)
        self._mixed.connect(lambda p: self._mix_done(p))
        win.prod.bridge.event.connect(self._on_event)
        self._jobs = {}

    def run(self, opts: dict, export: dict | None, base: Path, final_asr: dict | None = None):
        w = self.win
        project, (a, b) = (export or {}).get("project") or w.editor.project, \
            (export or {}).get("range") or (0, w.editor.project.length)
        if final_asr is None:
            final_asr = transcript_for(w, project)       # reuse a transcription of this exact timeline
        from .dialogs import confirm_targets           # overwrite protection for every sidecar file
        if not confirm_targets(w, [M.target(base, k) for k in opts["formats"]]):
            w._log("Subtitles / metadata not written (existing files kept).")
            return
        info, km, kinds = gather(w.gen, project)
        name = w._default_name()
        w._log(f"Writing subtitles / metadata for {Path(base).name}…")
        w._busy_meter(True, "Writing subtitles / metadata…")

        def work():
            try:
                ex = None
                if export:
                    f = Path(export["output"])
                    pr = M.probe(f)
                    ex = {"file": f.name, "sha256": M.file_sha256(f), "format": f.suffix.lstrip(".").lower(),
                          "source": export.get("source"), "lossy": f.suffix.lstrip(".").lower() in LOSSY,
                          "sample_rate": pr.get("sample_rate") or export.get("sample_rate"),
                          "channels": pr.get("channels") or export.get("channels"), "frames": pr.get("frames")}
                sil = M.measure_silence(Path(export["output"])) if export else []
                meta = M.build(project, a=a, b=b, info=info, key_map=km, kinds=kinds, export=ex,
                               production_id=opts.get("production_id", ""), project_name=name, final_asr=final_asr,
                               silence=sil, sections=M.section_dicts(project, stale_sections(project)))
                files = M.write_all(meta, base, opts["formats"], opts["max_chars"], opts["max_lines"], opts["max_dur"])
                self._finished.emit({"files": [str(p) for p in files], "warnings": meta["warnings"]})
            except Exception as e:
                self._finished.emit({"error": str(e) or type(e).__name__})
        QThreadPool.globalInstance().start(work)

    def transcribe_then_run(self, opts, export, base):
        """Whisper on the exported file (worker inspect_file), then write with its words."""
        w = self.win
        script = (w.gen.info or {}).get("script") or w.script.toPlainText()
        out = Path(export["output"]).parent / ".zv_transcripts"
        jid = w.bridge.submit("inspect_file", audio=export["output"], text=script or " ", out_dir=str(out)) \
            if w.bridge.ready else None
        if jid is None:
            w._log("Transcription: engine not ready; writing without it.")
            return self.run(opts, export, base)
        self._jobs[jid] = (opts, export, base, out / (Path(export["output"]).name + ".asr.json"))
        w._log("Transcribing the final audio (Whisper)…")
        w._busy_meter(True, "Transcribing final audio…")

    def _on_event(self, ev):
        if ev.get("id") not in self._jobs or ev.get("type") not in ("result", "error", "cancelled"):
            return
        opts, export, base, asr = self._jobs.pop(ev["id"])
        final = M._load_asr(asr) if ev["type"] == "result" else None
        if final is None:
            self.win._log(f"Transcription failed ({ev.get('error') or 'no result'}); writing without it.")
        self.run(opts, export, base, final)

    # ---------- Generate Subtitles (final combined audio) ----------
    def preview_meta(self, opts, final_asr=None):
        w = self.win
        project = w.editor.project
        ex = getattr(w, "_last_export", None)
        ex = ex if ex and ex.get("project") == project else None
        info, km, kinds = gather(w.gen, project)
        a, b = (ex or {}).get("range") or (0, project.length)
        exd = None
        if ex:
            f = Path(ex["output"]); pr = M.probe(f)
            exd = {"file": f.name, "sha256": M.file_sha256(f), "format": f.suffix.lstrip(".").lower(),
                   "source": ex.get("source"), "lossy": f.suffix.lstrip(".").lower() in LOSSY,
                   "sample_rate": pr.get("sample_rate") or ex.get("sample_rate"),
                   "channels": pr.get("channels") or ex.get("channels"), "frames": pr.get("frames")}
        meta = M.build(project, a=a, b=b, info=info, key_map=km, kinds=kinds, export=exd,
                       production_id=opts.get("production_id", ""), project_name=w._default_name(),
                       final_asr=final_asr or transcript_for(w, project),
                       sections=M.section_dicts(project, stale_sections(project)))
        return meta, ex

    def transcribe_timeline(self, on_done):
        """Render the timeline mix (what export renders) and transcribe it with Faster Whisper (worker), with a
        cancellable progress dialog. on_done(asr dict | None)."""
        from PySide6.QtCore import QElapsedTimer, QTimer
        from PySide6.QtWidgets import QProgressDialog
        from .production import write_mix
        w = self.win
        if not w.bridge.ready:
            QMessageBox.information(w, "Generate Subtitles", "The engine is still starting; try again in a moment.")
            return on_done(None)
        project, audio = w.editor.project, w.editor.sources.audio
        out = w.prod.renders_dir() / "subtitles"
        dur = project.length / M.SR
        dlg = QProgressDialog(f"Preparing the final audio ({dur:,.1f} s)…", "Cancel", 0, 0, w)
        dlg.setWindowTitle("Generate Subtitles"); dlg.setMinimumDuration(0); dlg.setAutoClose(False); dlg.show()
        clock = QElapsedTimer(); clock.start()
        state = {"jid": None, "cancel": False}
        tick = QTimer(dlg, interval=500)
        tick.timeout.connect(lambda: dlg.setLabelText(
            f"Transcribing the final audio with Faster Whisper ({dur:,.1f} s)… {clock.elapsed() // 1000} s"
            if state["jid"] else dlg.labelText()))
        tick.start()

        def finish(asr):
            tick.stop(); dlg.close()
            on_done(asr)

        def cancel():
            state["cancel"] = True
            if state["jid"]:
                w.bridge.cancel(state["jid"])
            w._log("Transcription cancelled; nothing was written.")
            finish(None)
        dlg.canceled.connect(cancel)

        def rendered(path):
            if state["cancel"]:
                return
            if path is None:
                return finish(None)
            jid = w.bridge.submit("inspect_file", audio=str(path), text=(w.gen.info or {}).get("script") or " ",
                                  out_dir=str(out))
            if jid is None:
                QMessageBox.warning(w, "Generate Subtitles", "The engine is not ready.")
                return finish(None)
            state["jid"] = jid

            def ev(e):
                if e.get("id") != jid or e.get("type") not in ("result", "error", "cancelled"):
                    return
                w.bridge.event.disconnect(ev)
                if state["cancel"]:
                    return
                asr = M._load_asr(out / (Path(path).name + ".asr.json")) if e["type"] == "result" else None
                if asr is None:
                    QMessageBox.warning(w, "Generate Subtitles", f"Transcription failed: {e.get('error') or e['type']}")
                    return finish(None)
                asr = {**asr, "timeline": True}
                w._transcript = {"project": project, "asr": asr}
                w._log(f"Transcribed the final audio: {len(asr.get('words') or [])} words.")
                finish(asr)
            w.bridge.event.connect(ev)
        self._mix_done = rendered

        def work():
            try:
                p = write_mix(project, audio, 0, project.length, out / "final_mix.wav")
            except Exception as e:
                w._log(f"Generate Subtitles: {e}"); p = None
            self._mixed.emit(p)
        QThreadPool.globalInstance().start(work)

    _mixed = Signal(object)


    def _on_finished(self, r):
        w = self.win
        w._busy_meter(False)
        self.done.emit(r)
        if "error" in r:
            w._log(f"Subtitles / metadata: {r['error']}")
            QMessageBox.warning(w, "Subtitles and metadata", r["error"])
            return
        w._log(f"Wrote {', '.join(Path(f).name for f in r['files'])}")
        if r["warnings"] and not getattr(w, "_quiet_metadata", False):
            QMessageBox.information(w, "Subtitles and metadata", "Written:\n" + "\n".join(
                Path(f).name for f in r["files"]) + "\n\nPlease check:\n• " + "\n• ".join(r["warnings"]))


def transcript_for(win, project):
    t = getattr(win, "_transcript", None)
    return t["asr"] if t and t["project"] == project else None


class PreviewDialog(QDialog):
    """Subtitles exactly as they will be written, with what is (not) covered; Export writes the chosen formats."""
    def __init__(self, parent, meta, opts, can_transcribe: bool):
        super().__init__(parent)
        from PySide6.QtWidgets import QPlainTextEdit, QPushButton
        self.setWindowTitle("Subtitle preview"); self.resize(640, 520)
        self.action = None
        cl = M.cues(meta, opts["max_chars"], opts["max_lines"], opts["max_dur"])
        v = QVBoxLayout(self)
        miss = M.needs_transcription(meta)
        sr = meta["timeline"]["positions_rate"]
        head = (f"{len(cl)} subtitle(s) for {meta['timeline']['frames_48k'] / M.SR:,.3f} s of audio"
                + (f" · {sum(1 for c in cl if c['timing'] == 'estimated')} with estimated timing" if cl else "")
                + (f"<br>⚠ {len(miss)} part(s) have no known text — transcribe the final audio." if miss else "")
                + ("<br>" + "<br>".join("• " + x for x in meta["warnings"][:6]) if meta["warnings"] else ""))
        lab = QLabel(head); lab.setWordWrap(True); v.addWidget(lab)
        text = QPlainTextEdit(M.srt(meta, cl) if cl else "(no subtitles yet)"); text.setReadOnly(True)
        v.addWidget(text, 1)
        row = QHBoxLayout()
        self.b_tr = QPushButton("Transcribe Final Audio")
        self.b_tr.setEnabled(can_transcribe)
        self.b_tr.setToolTip("Faster Whisper on the final combined audio; measured words are reused where they exist.")
        self.b_tr.clicked.connect(lambda: self._done("transcribe"))
        self.b_ex = QPushButton("Export…"); self.b_ex.setEnabled(bool(cl)); self.b_ex.setDefault(bool(cl))
        self.b_ex.clicked.connect(lambda: self._done("export"))
        close = QPushButton("Close"); close.clicked.connect(self.reject)
        row.addWidget(self.b_tr); row.addStretch(1); row.addWidget(self.b_ex); row.addWidget(close)
        v.addLayout(row)
        self.cues = cl

    def _done(self, a):
        self.action = a
        self.accept()


def generate_subtitles(win):
    """File → Generate Subtitles: options, (transcription when text is missing), preview, export."""
    if not win.editor.project.length:
        win._log("Generate Subtitles: the timeline is empty.")
        return
    ex = getattr(win, "_last_export", None)
    ex = ex if ex and ex.get("project") == win.editor.project else None
    dlg = MetadataDialog(win, getattr(win, "production_id", ""), ("srt", "vtt", "csv", "json", "txt", "chapters"),
                         win.settings, "Subtitles are timed from the final combined audio (pauses and edits included). "
                         "Text that is not known yet can be transcribed with Faster Whisper.",
                         name=Path(ex["output"]).stem if ex else win._default_name())
    if dlg.exec() != QDialog.Accepted:
        return
    opts = dlg.options()
    win.set_production_id(opts["production_id"])
    meta, ex = win.metadata.preview_meta(opts)
    if opts["transcribe"] or (M.needs_transcription(meta) and not transcript_for(win, win.editor.project) and
                              QMessageBox.question(win, "Generate Subtitles", f"{len(M.needs_transcription(meta))} "
                                                   "part(s) of the audio have no reliable transcript. Transcribe the "
                                                   "final combined audio now (Faster Whisper)?") == QMessageBox.Yes):
        return win.metadata.transcribe_timeline(lambda asr: _preview(win, opts, asr))
    _preview(win, opts, None)


def _preview(win, opts, asr):
    meta, ex = win.metadata.preview_meta(opts, asr)
    pv = PreviewDialog(win, meta, opts, win.bridge.ready)
    pv.exec()
    if pv.action == "transcribe":
        return win.metadata.transcribe_timeline(lambda a: _preview(win, opts, a))
    if pv.action != "export":
        return
    base = base_for(win, ex, opts)
    if base:
        win.metadata.run(opts, ex, base, asr or transcript_for(win, win.editor.project))


def base_for(win, ex, opts) -> Path | None:
    """<folder>/<name> for every format: next to the matching audio export, else a folder the user picks.
    The user's name is kept (only characters Windows forbids are replaced)."""
    name = M.safe_filename(opts.get("name") or (Path(ex["output"]).stem if ex else win._default_name()))
    if ex:
        return Path(ex["output"]).parent / name
    d = Path(win.settings.get("paths/last_project_dir") or win.settings.get("paths/projects"))
    f, _ = QFileDialog.getSaveFileName(win, "Save subtitles / metadata as", str(d / name), "All files (*)")
    if not f:
        return None
    base = Path(f)
    for k in M.FORMATS:                               # "name.srt" / "name.chapters.txt" -> "name"
        sfx = "." + M.EXT.get(k, k)
        if base.name.lower().endswith(sfx):
            base = base.with_name(base.name[: -len(sfx)]); break
    return base.with_name(M.safe_filename(base.name))


def start(win, formats, export: dict | None = None):
    """Menu entry: use the latest export of THIS timeline; otherwise offer to export audio first."""
    ex = export or getattr(win, "_last_export", None)
    if ex and ex.get("project") is not win.editor.project and ex.get("project") != win.editor.project:
        ex = None
    note = (f"Describes {Path(ex['output']).name} (the latest export of this timeline)." if ex else
            "No exported audio matches the current timeline: timings will be timeline positions without an audio "
            "fingerprint. Export Audio with “Also write subtitles / metadata” is recommended.")
    dlg = MetadataDialog(win, getattr(win, "production_id", ""), formats, win.settings, note,
                         name=Path(ex["output"]).stem if ex else win._default_name())
    if dlg.exec() != QDialog.Accepted:
        return None
    opts = dlg.options()
    win.set_production_id(opts["production_id"])
    base = base_for(win, ex, opts)
    if not base:
        return None
    if opts["transcribe"] and not ex:                     # transcribe the timeline mix (no export yet)
        return win.metadata.transcribe_timeline(lambda asr: win.metadata.run(opts, None, base, asr))
    return win.metadata.transcribe_then_run(opts, ex, base) if opts["transcribe"] else win.metadata.run(opts, ex, base)
