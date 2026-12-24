"""Export Audio and Export Stems / Edit in Audacity dialogs (UI_DESIGN.md §5), and the New Voice Profile dialog
(Phase 6B). They only collect options; the controllers / worker do the work."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget)

from ..export import SPEC, protected_reason

FORMATS = tuple((k, v["label"], v["ext"]) for k, v in SPEC.items())
EXT = {k: e for k, _, e in FORMATS}
FORMAT_NOTES = {
    "wav": "Uncompressed. 24-bit for production; 32-bit float keeps headroom for further editing.",
    "aiff": "Uncompressed (Apple). Same quality as WAV.",
    "flac": "Lossless, about half the size of WAV. Compression changes only speed and size, never quality.",
    "mp3": "Lossy, universal. 320 kbps CBR or VBR V0 for best quality; 128–192 kbps for spoken word.",
    "aac": "Lossy (raw ADTS stream). Good quality at lower bitrates than MP3.",
    "m4a": "AAC in an MP4 container — best for Apple devices and podcasts with metadata.",
    "ogg": "Lossy, open (Vorbis). Quality 6 ≈ 190 kbps; 8–10 for archiving.",
    "opus": "Lossy, very efficient for speech; always 48 kHz. 64–96 kbps is transparent for voice.",
    "wma": "Lossy (Windows Media Audio 2) for older Windows software.",
}


def confirm_targets(parent, targets: list[Path]) -> bool | None:
    """None = refused (protected location); False = the user declined replacing; True = OK (replace confirmed)."""
    for t in targets:
        why = protected_reason(t)
        if why:
            QMessageBox.warning(parent, "Export", f"Cannot write {t.name}:\n{why}")
            return None
    existing = [t for t in targets if t.exists()]
    if not existing:
        return True
    names = "\n".join(t.name for t in existing[:8]) + ("\n…" if len(existing) > 8 else "")
    return QMessageBox.question(parent, "Replace files?", f"These files already exist and will be replaced:\n{names}"
                                ) == QMessageBox.Yes


def _path_row(edit: QLineEdit, pick) -> QWidget:
    w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0)
    b = QPushButton("Browse…"); b.clicked.connect(pick)
    h.addWidget(edit, 1); h.addWidget(b)
    return w


class ExportDialog(QDialog):
    def __init__(self, parent, default_path: Path, has_selection: bool, master: dict | None, master_current: bool,
                 title: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Export Audio")
        self.fmt = QComboBox()
        for k, label, ext in FORMATS:
            self.fmt.addItem(f"{label} ({ext})", k)
        self.fmt.setCurrentIndex(self.fmt.findData("wav"))
        self.rate = QComboBox()
        self.depth = QComboBox(); self.bitrate = QComboBox(); self.quality = QComboBox(); self.compression = QComboBox()
        self.depth.setToolTip("Bits per sample (PCM / FLAC). 24-bit is the production standard.")
        self.bitrate.setToolTip("Data rate of the lossy encoder: higher = better quality, larger file.")
        self.quality.setToolTip("Variable-bitrate quality (MP3: V0 best … V6; Vorbis: 10 best … 0).")
        self.compression.setToolTip("FLAC compression effort: 0 fastest … 12 smallest. Lossless at every level.")
        self.fmt_note = QLabel(); self.fmt_note.setObjectName("muted"); self.fmt_note.setWordWrap(True)
        self.ch = QComboBox(); self.ch.addItem("Stereo", 2); self.ch.addItem("Mono", 1)
        self.range = QComboBox(); self.range.addItem("Whole project", "all")
        if has_selection:
            self.range.addItem("Selection", "sel")
        self.source = QComboBox()
        self.source.addItem("Mastered mix", "mastered"); self.source.addItem("Unmastered mix", "mix")
        usable = bool(master) and master_current
        if not usable:
            self.source.model().item(0).setEnabled(False)
            self.source.setCurrentIndex(1)
        self.path = QLineEdit(str(default_path))
        self.title = QLineEdit(title); self.artist = QLineEdit()
        self.loud = QLabel(); self.loud.setObjectName("muted"); self.loud.setWordWrap(True)
        self.master, self.usable = master, usable
        f = QFormLayout()
        self._rows = {}
        for lab, w in (("Format", self.fmt), ("", self.fmt_note), ("Sample rate", self.rate), ("Bit depth", self.depth),
                       ("Bitrate", self.bitrate), ("Quality", self.quality), ("Compression", self.compression),
                       ("Channels", self.ch), ("Range", self.range),
                       ("Source", self.source), ("File", _path_row(self.path, self._pick)), ("Title", self.title),
                       ("Artist", self.artist)):
            f.addRow(lab, w)
            self._rows[w] = f
        self._form = f
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        note = QLabel("Exports are new files; the master and the takes are never changed. Lossy formats are always "
                      "encoded from the 48 kHz / 24-bit render.")
        note.setObjectName("muted"); note.setWordWrap(True)
        self.meta = QCheckBox("Also write subtitles / timeline metadata (SRT, WebVTT, CSV, JSON, TXT)…")
        self.meta.setToolTip("Written next to the audio file and describing exactly that file.")
        v = QVBoxLayout(self); v.addLayout(f); v.addWidget(self.loud); v.addWidget(note); v.addWidget(self.meta)
        v.addWidget(bb)
        for c in (self.source, self.ch):
            c.currentIndexChanged.connect(self._update)
        self.fmt.currentIndexChanged.connect(self._format_changed)
        self.bitrate.currentIndexChanged.connect(self._mode_changed)
        self.quality.currentIndexChanged.connect(self._mode_changed)
        self._format_changed()
        if master and master.get("report"):
            self.ch.setCurrentIndex(0 if master["report"]["channels"] == "stereo" else 1)
        self._update()

    def _pick(self):
        ext = EXT[self.fmt.currentData()]
        p, _ = QFileDialog.getSaveFileName(self, "Export to", self.path.text(), f"Audio (*{ext})",
                                           options=QFileDialog.Option.DontConfirmOverwrite)   # confirmed on Export
        if p:
            self.path.setText(p)

    def _format_changed(self, *_):
        k = self.fmt.currentData()
        sp = SPEC[k]
        self.fmt_note.setText(FORMAT_NOTES.get(k, ""))
        keep = self.rate.currentData() or 48000
        self.rate.clear()
        for r in sp["rates"]:
            self.rate.addItem(f"{r:,} Hz".replace(",", " "), r)
        self.rate.setCurrentIndex(max(0, self.rate.findData(keep if keep in sp["rates"] else
                                                            (48000 if 48000 in sp["rates"] else sp["rates"][-1]))))
        labels = {"bit_depth": lambda v: "32-bit float" if v == 32 else f"{v}-bit",
                  "bitrate": lambda v: "VBR (quality)" if v is None and k == "mp3" else
                  "quality mode" if v is None else f"{v} kbps" + (" CBR" if k == "mp3" else ""),
                  "quality": lambda v: "CBR (bitrate)" if v is None and k == "mp3" else "bitrate mode" if v is None
                  else (f"V{v}" if k == "mp3" else f"q{v}"),
                  "compression": lambda v: f"{v}" + (" (default)" if v == 5 else "")}
        for key, box in (("bit_depth", self.depth), ("bitrate", self.bitrate), ("quality", self.quality),
                         ("compression", self.compression)):
            box.blockSignals(True); box.clear()
            on = key in sp
            if on:
                allowed, default = sp[key]
                for v in allowed:
                    box.addItem(labels[key](v), v)
                box.setCurrentIndex(max(0, box.findData(default)))
            box.blockSignals(False)
            self._form.setRowVisible(box, on)
        self._update()

    def _mode_changed(self, *_):
        """MP3: a VBR quality disables the CBR bitrate and vice versa; Vorbis: quality or bitrate."""
        k = self.fmt.currentData()
        if k not in ("mp3", "ogg"):
            return
        sender = self.sender()
        other = self.quality if sender is self.bitrate else self.bitrate
        if sender is not None and sender.currentData() is not None and other.currentData() is not None:
            other.blockSignals(True); other.setCurrentIndex(other.findData(None)); other.blockSignals(False)
        if self.bitrate.currentData() is None and self.quality.currentData() is None:   # one mode must be on
            box = self.quality if sender is self.bitrate else self.bitrate
            key = "quality" if box is self.quality else "bitrate"
            allowed, default = SPEC[k][key]
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(default if default is not None else
                                             next(v for v in reversed(allowed) if v is not None)))
            box.blockSignals(False)

    def codec(self) -> dict:
        sp = SPEC[self.fmt.currentData()]
        out = {}
        for key, box in (("bit_depth", self.depth), ("bitrate", self.bitrate), ("quality", self.quality),
                         ("compression", self.compression)):
            if key in sp and box.currentData() is not None:
                out[key] = box.currentData()
        return out

    def _update(self, *_):
        ext = EXT[self.fmt.currentData()]
        self.path.setText(str(Path(self.path.text()).with_suffix(ext)))
        if self.source.currentData() == "mastered" and self.master:
            a = self.master["report"]["after"]
            self.loud.setText(f"Expected loudness: {a['integrated']:.1f} LUFS, true peak {a['true_peak']:.1f} dBTP "
                              "(from the master).")
        elif not self.usable:
            self.loud.setText("No current master: the unmastered mix is exported at its own level. Master it in the "
                              "Mastering tab to export the mastered mix.")
        else:
            self.loud.setText("Unmastered mix: exported at its own level.")

    overwrite = False

    def accept(self):
        ok = confirm_targets(self, [Path(self.path.text())])
        if ok:
            self.overwrite = Path(self.path.text()).exists()
            super().accept()

    def options(self, length: int, selection: tuple[int, int] | None) -> dict:
        rng = selection if self.range.currentData() == "sel" and selection else (0, length)
        return {"format": self.fmt.currentData(), "codec": self.codec(), "sample_rate": self.rate.currentData(),
                "channels": self.ch.currentData(), "range": rng, "source": self.source.currentData(),
                "dst": self.path.text(), "title": self.title.text().strip(), "artist": self.artist.text().strip(),
                "overwrite": self.overwrite, "metadata": self.meta.isChecked()}


class StemsDialog(QDialog):
    def __init__(self, parent, default_folder: Path, name: str, audacity: str | None, open_default: bool,
                 targets=None):
        super().__init__(parent)
        self.targets = targets or (lambda folder, name, labels: [])     # files the export would write
        self.overwrite = False
        self.setWindowTitle("Edit in Audacity" if open_default else "Export Stems")
        self.folder = QLineEdit(str(default_folder))
        self.name = QLineEdit(name)
        self.depth = QComboBox(); self.depth.addItem("24-bit", "PCM_24"); self.depth.addItem("32-bit float", "FLOAT")
        self.labels = QCheckBox("Sentence labels (labels.txt)"); self.labels.setChecked(True)
        self.open = QCheckBox("Open in Audacity after export")
        self.open.setChecked(open_default and bool(audacity)); self.open.setEnabled(bool(audacity))
        if not audacity:
            self.open.setToolTip("Audacity was not found. Set its path in Settings (paths/audacity).")
        f = QFormLayout()
        f.addRow("Folder", _path_row(self.folder, self._pick)); f.addRow("Name", self.name)
        f.addRow("Bit depth", self.depth); f.addRow("", self.labels); f.addRow("", self.open)
        info = QLabel("One WAV per track, all the same length (they add up to the mix), plus an Audacity project "
                      "list (.lof)." + ("" if audacity else " Audacity not found: open the .lof in Audacity yourself."))
        info.setObjectName("muted"); info.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        v = QVBoxLayout(self); v.addLayout(f); v.addWidget(info); v.addWidget(bb)

    def _pick(self):
        d = QFileDialog.getExistingDirectory(self, "Stems folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def accept(self):
        o = self.options()
        t = self.targets(o["folder"], o["name"], o["labels"])
        ok = confirm_targets(self, t)
        if ok:
            self.overwrite = any(x.exists() for x in t)
            super().accept()

    def options(self) -> dict:
        return {"folder": Path(self.folder.text()), "name": self.name.text().strip() or "stems",
                "overwrite": self.overwrite,
                "subtype": self.depth.currentData(), "labels": self.labels.isChecked(),
                "open_audacity": self.open.isChecked()}


CONSENT_TEMPLATE = ("I confirm that {who} and that the recordings were made with the speaker's knowledge. The voice "
                    "will only be used as agreed, and the voice data stays on this computer.")


class NewVoiceDialog(QDialog):
    """Create an additional voice profile from reference recordings — only with a confirmed consent record."""

    def __init__(self, parent=None, existing_ids: set[str] = frozenset()):
        super().__init__(parent)
        from ..voices import AUDIO_EXT, slugify
        self._slugify, self.existing = slugify, set(existing_ids)
        self.setWindowTitle("New Voice Profile")
        self.setMinimumWidth(520)
        v = QVBoxLayout(self)
        intro = QLabel("Only your own voice, or a voice you have explicit permission to clone. 30–60 s of clear "
                       "speech in a quiet room works best (minimum 5 s). Recordings are copied into the private "
                       "voice_samples folder unchanged and never uploaded.")
        intro.setWordWrap(True); v.addWidget(intro)
        f = QFormLayout()
        self.name = QLineEdit(); self.name.setPlaceholderText("e.g. Studio Voice — Sam")
        self.speaker = QLineEdit(); self.speaker.setPlaceholderText("Full name of the person speaking")
        self.relation = QComboBox()
        self.relation.addItems(["This is my own voice", "The speaker gave me explicit permission"])
        self.relation.currentIndexChanged.connect(self._fill_statement)
        self.statement = QPlainTextEdit(); self.statement.setFixedHeight(80)
        f.addRow("Profile name", self.name); f.addRow("Speaker", self.speaker); f.addRow("Relationship", self.relation)
        f.addRow("Consent statement", self.statement)
        v.addLayout(f)
        self.files = QListWidget(); self.files.setFixedHeight(90)
        row = QHBoxLayout()
        b_add = QPushButton("Add recordings…"); b_rm = QPushButton("Remove")
        b_add.clicked.connect(lambda: self._add(AUDIO_EXT)); b_rm.clicked.connect(
            lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()])
        row.addWidget(b_add); row.addWidget(b_rm); row.addStretch(1)
        v.addWidget(QLabel("Reference recordings")); v.addWidget(self.files); v.addLayout(row)
        self.confirm = QCheckBox("I confirm the statement above is true. I understand that cloning a voice without "
                                 "permission is not allowed.")
        self.confirm.toggled.connect(self._validate)
        v.addWidget(self.confirm)
        self.msg = QLabel(); self.msg.setObjectName("badge_warn"); self.msg.setWordWrap(True); v.addWidget(self.msg)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.button(QDialogButtonBox.Ok).setText("Create profile")
        self.bb.accepted.connect(self.accept); self.bb.rejected.connect(self.reject)
        v.addWidget(self.bb)
        for w in (self.name, self.speaker):
            w.textChanged.connect(self._validate)
        self.speaker.textChanged.connect(self._fill_statement)
        self.statement.textChanged.connect(self._validate)
        self._fill_statement()

    def _fill_statement(self, *_):
        who = ("this is my own voice" if self.relation.currentIndex() == 0 else
               f"{self.speaker.text().strip() or 'the speaker'} explicitly allowed me to create and use a voice "
               "profile of their voice")
        self.statement.setPlainText(CONSENT_TEMPLATE.format(who=who))

    def _add(self, exts):
        pat = " ".join(f"*{e}" for e in sorted(exts))
        paths, _ = QFileDialog.getOpenFileNames(self, "Reference recordings", "", f"Audio ({pat})")
        have = {self.files.item(i).text() for i in range(self.files.count())}
        for pth in paths:
            if pth not in have:
                self.files.addItem(pth)
        self._validate()

    def ids(self) -> tuple[str, str]:
        speaker = self._slugify(self.speaker.text())
        return speaker, self._slugify(self.name.text())

    def values(self) -> dict:
        speaker, profile = self.ids()
        return {"speaker": speaker, "profile": profile, "name": self.name.text().strip(),
                "speaker_name": self.speaker.text().strip(), "relation": self.relation.currentText(),
                "statement": self.statement.toPlainText().strip(),
                "references": [self.files.item(i).text() for i in range(self.files.count())]}

    def _validate(self, *_):
        speaker, profile = self.ids()
        why = ("Enter a profile name." if not self.name.text().strip() else
               "Enter the speaker's name." if not self.speaker.text().strip() else
               "A profile with this name already exists for this speaker." if f"{speaker}/{profile}" in self.existing
               else "Add at least one recording." if not self.files.count() else
               "The consent statement is required." if not self.statement.toPlainText().strip() else
               "Confirm consent to continue." if not self.confirm.isChecked() else "")
        self.msg.setText(why); self.msg.setVisible(bool(why))
        self.bb.button(QDialogButtonBox.Ok).setEnabled(not why)
