"""File → Export Video Production Package (Phase 6J-B): dialog, missing-text check (offers final-audio transcription
via the 6J-A path), background build with progress and Cancel. The package itself: zerovoice.package."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressDialog,
                               QRadioButton, QVBoxLayout)

from .. import metadata as M
from .. import package as PK
from .metadata_export import gather, stale_sections, transcript_for

LABELS = {"srt": "SRT subtitles", "vtt": "WebVTT subtitles", "txt": "Transcript TXT", "chapters": "YouTube chapters",
          "csv": "Sentence CSV", "json": "Timeline JSON", "sections": "Sections + chapters JSON",
          "report": "Quality / inspection report"}


class PackageDialog(QDialog):
    def __init__(self, win, meta: dict, mastered: str | None):
        super().__init__(win)
        self.setWindowTitle("Export Video Production Package"); self.resize(560, 0)
        self.meta = meta
        v = QVBoxLayout(self); f = QFormLayout(); v.addLayout(f)
        self.name = QLineEdit(win._default_name()); f.addRow("Package name", self.name)
        self.pid = QLineEdit(getattr(win, "production_id", "")); self.pid.setPlaceholderText("Optional")
        f.addRow("Production ID", self.pid)
        self.kind = QComboBox(); self.kind.addItem("Long-form video", "long"); self.kind.addItem("Short", "short")
        f.addRow("Video", self.kind)
        self.source = QComboBox()
        self.source.addItem(f"Mastered ({mastered})" if mastered else "Mastered (master the timeline first)", "mastered")
        self.source.addItem("Unmastered mix", "mix")
        self.source.model().item(0).setEnabled(bool(mastered))
        self.source.setCurrentIndex(0 if mastered else 1)
        f.addRow("Audio", self.source)
        self.ch = QComboBox(); self.ch.addItem("Stereo", 2); self.ch.addItem("Mono", 1); f.addRow("Channels", self.ch)
        self.bits = QComboBox(); self.bits.addItem("48 kHz / 24-bit PCM WAV", 24)
        self.bits.addItem("48 kHz / 16-bit PCM WAV", 16); f.addRow("Format", self.bits)
        self.inc = {}
        grid = QVBoxLayout()
        for k in PK.SUPPLEMENTS:
            self.inc[k] = QCheckBox(LABELS[k]); self.inc[k].setChecked(True); grid.addWidget(self.inc[k])
        f.addRow("Include", grid)
        self.kind.currentIndexChanged.connect(lambda: self.inc["chapters"].setChecked(self.kind.currentData() == "long"))
        h = QHBoxLayout(); self.as_folder, self.as_zip = QRadioButton("Folder"), QRadioButton("ZIP file")
        self.as_folder.setChecked(True); g = QButtonGroup(self); g.addButton(self.as_folder); g.addButton(self.as_zip)
        h.addWidget(self.as_folder); h.addWidget(self.as_zip); h.addStretch(); f.addRow("Save as", h)
        self.preview = QLabel(); self.preview.setWordWrap(True); self.preview.setTextFormat(Qt.RichText)
        v.addWidget(self.preview)
        for w in (self.name, self.as_zip):
            (w.textChanged if isinstance(w, QLineEdit) else w.toggled).connect(self._preview)
        for c in self.inc.values():
            c.toggled.connect(self._preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export…")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); v.addWidget(bb)
        self._preview()

    def _preview(self, *_):
        n = M.safe_filename(self.name.text())
        files = [f"audio/{n}.wav"] + [f"{PK.SUB_DIR[k]}/{n}." + {"chapters": "chapters.txt", "sections": "sections.json",
                                                                 "report": "report.json"}.get(k, k)
                                      for k in PK.SUPPLEMENTS if self.inc[k].isChecked()] + ["manifest.json"]
        m = self.meta
        cl = M.cues(m)
        miss = M.needs_transcription(m)
        warn = list(m.get("warnings") or [])
        if miss:
            warn.insert(0, f"{len(miss)} part(s) have no known text — you will be offered a transcription of the "
                           "final audio.")
        insp = PK.inspection(m)
        if insp["unresolved_errors"]:
            warn.append(f"Unresolved speech errors in {len(insp['unresolved_errors'])} segment(s).")
        self.preview.setText(
            f"<b>{n}{'.zip' if self.as_zip.isChecked() else '/'}</b> · {m['timeline']['frames_48k'] / M.SR:,.3f} s · "
            f"{len(m.get('sections') or [])} section(s) · {len(cl)} subtitle(s) so far · inspection {insp['status']}"
            "<br>" + " · ".join(files)
            + ("".join(f"<br>⚠ {w}" for w in warn[:6])))

    def options(self) -> dict | None:
        if self.exec() != QDialog.Accepted:
            return None
        return {"name": M.safe_filename(self.name.text()), "production_id": self.pid.text().strip(),
                "kind": self.kind.currentData(), "source": self.source.currentData(), "channels": self.ch.currentData(),
                "bits": self.bits.currentData(), "include": [k for k, c in self.inc.items() if c.isChecked()],
                "zip": self.as_zip.isChecked()}


class PackageExporter(QObject):
    done = Signal(object)                     # manifest | {"error"} | {"cancelled"}
    _progress = Signal(str, float)
    _finished = Signal(object)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)
        self.dlg = None

    def start(self):
        w = self.win
        if self.dlg:                                     # already building: never start a second package
            self.dlg.raise_()
            return
        project = w.editor.project
        if not project.length:
            QMessageBox.information(w, "Video Production Package", "The timeline is empty.")
            return
        pr = w.prod
        mastered = (pr.master_info["report"].get("preset") or "mastered") if pr.master_current() else None
        meta = w.metadata.preview_meta({"production_id": getattr(w, "production_id", "")})[0]
        o = PackageDialog(w, meta, mastered).options()
        if not o:
            return
        subs = {"srt", "vtt", "txt", "csv"} & set(o["include"])
        if subs and M.needs_transcription(meta) and w.bridge.ready:
            if QMessageBox.question(w, "Video Production Package",
                                    "Some parts have no reliable text or timing. Transcribe the final audio with "
                                    "Faster Whisper now? (No: those parts get no subtitles.)") == QMessageBox.Yes:
                w.metadata.transcribe_timeline(lambda asr: self._choose(o, asr) if asr is not None else None)
                return
        self._choose(o, transcript_for(w, project))

    def _choose(self, o, asr):
        w = self.win
        d = Path(w.settings.get("paths/last_project_dir") or w.settings.get("paths/projects"))
        if o["zip"]:
            f, _ = QFileDialog.getSaveFileName(w, "Save package as", str(d / f"{o['name']}.zip"), "ZIP (*.zip)")
            if not f:
                return
            out = Path(f).with_suffix(".zip")
        else:
            f = QFileDialog.getExistingDirectory(w, "Folder for the package", str(d))
            if not f:
                return
            out = Path(f) / o["name"]
        from .dialogs import confirm_targets
        if not confirm_targets(w, [out]):
            w._log("Package not written (the existing package was kept).")
            return
        if o["production_id"]:
            w.set_production_id(o["production_id"])
        self.run(o, out, asr)

    def run(self, o: dict, out: Path, asr=None):
        w = self.win
        project = w.editor.project
        info, km, kinds = gather(w.gen, project)
        pr = w.prod
        master = Path(pr.master_info["output"]) if o["source"] == "mastered" and pr.master_current() else None
        kw = dict(name=o["name"], out=out, zip_=o["zip"], source=o["source"], master=master,
                  master_preset=(pr.master_info or {}).get("report", {}).get("preset") if master else None,
                  channels=o["channels"], bits=o["bits"], kind=o["kind"], include=o["include"], info=info,
                  key_map=km, kinds=kinds, final_asr=asr if asr is not None else transcript_for(w, project),
                  production_id=o["production_id"], project_name=w._default_name(),
                  sections=M.section_dicts(project, stale_sections(project)),
                  subtitle_opts={"max_chars": int(w.settings.get("subtitles/max_chars")),
                                 "max_lines": int(w.settings.get("subtitles/max_lines")),
                                 "max_dur": float(w.settings.get("subtitles/max_duration"))})
        self.cancel_flag = threading.Event()
        self.dlg = QProgressDialog("Preparing…", "Cancel", 0, 100, w)
        self.dlg.setWindowTitle("Video Production Package"); self.dlg.setMinimumDuration(0); self.dlg.setAutoClose(False)
        self.dlg.canceled.connect(self.cancel_flag.set)
        self.dlg.show()
        w._busy_meter(True, "Building the production package…")
        audio = w.editor.sources.audio

        def work():
            try:
                res = PK.build(project, audio, cancel=self.cancel_flag.is_set,
                               progress=lambda s, f=None: self._progress.emit(s, f or 0.0), **kw)
                res = {"manifest": res, "out": str(out)}
            except PK.Cancelled:
                res = {"cancelled": True}
            except Exception as e:                       # noqa: BLE001 - reported to the user
                res = {"error": str(e)}
            self._finished.emit(res)
        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, stage: str, frac: float):
        if self.dlg:
            self.dlg.setLabelText(stage + "…"); self.dlg.setValue(round(frac * 100))
            self.win._busy_meter(True, f"Production package: {stage} ({frac:.0%})")

    def _on_finished(self, r):
        w = self.win
        if self.dlg:
            self.dlg.close(); self.dlg = None
        w._busy_meter(False)
        if r.get("cancelled"):
            w._log("Video Production Package cancelled; nothing was written.")
        elif r.get("error"):
            QMessageBox.warning(w, "Video Production Package", f"The package was not written:\n{r['error']}")
        else:
            m = r["manifest"]
            warn = "".join(f"\n⚠ {x}" for x in m["warnings"][:8])
            w._log(f"Video Production Package written and validated: {r['out']} ({len(m['files'])} files, "
                   f"{m['audio']['duration_s']:.3f} s, {m['quality']['integrated_lufs']:.1f} LUFS)")
            QMessageBox.information(w, "Video Production Package",
                                    f"Package written and validated:\n{r['out']}\n\n{len(m['files'])} files · "
                                    f"{m['audio']['duration_s']:,.3f} s · {m['subtitles']['cues']} subtitles · "
                                    f"inspection {m['inspection']['status']}{warn}")
        self.done.emit(r)
