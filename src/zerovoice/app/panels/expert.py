"""Voice Expert (Phase 6B): presets, accent, AI generation controls, audio post-processing, sentence delivery.

Two kinds of controls, kept visibly separate:
- MODEL controls: only settings the Qwen3-TTS Base model genuinely supports. Defaults come from the model's own
  generation_config.json; only values that differ are sent, so at defaults the approved presets are bit-identical.
- AUDIO post-processing (postfx.py): speed, pitch, gain, trim and pauses, applied to processed copies after
  generation. The takes themselves are never changed; at defaults nothing is processed.
There are no emotion sliders: the Base model has no emotion input, and a fake control would mislead.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                               QInputDialog, QLabel, QMessageBox, QPushButton, QScrollArea, QSlider, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from ... import postfx
from ...accent import ACCENTS, ORIGINAL
from ...user_presets import PresetError, UserPresets

from zerovoice.paths import model as _model  # noqa: E402
MODEL_CONFIG = _model("Qwen3-TTS-12Hz-1.7B-Base") / "generation_config.json"
FALLBACK = {"do_sample": True, "repetition_penalty": 1.05, "temperature": 0.9, "top_p": 1.0, "top_k": 50,
            "subtalker_dosample": True, "subtalker_temperature": 0.9, "subtalker_top_p": 1.0, "subtalker_top_k": 50,
            "max_new_tokens": 8192}
# name: (label, kind, min, max, step, decimals, help)
SPEC = {
    "temperature": ("Temperature", float, 0.05, 2.0, 0.05, 2,
                    "Randomness of the main speech-code sampling. Higher = more varied, expressive delivery (and more "
                    "risk of odd words); lower = steadier, flatter."),
    "top_k": ("Top-k", int, 1, 500, 1, 0, "Sample only from the k most likely speech codes. Lower = safer, less varied."),
    "top_p": ("Top-p", float, 0.05, 1.0, 0.05, 2,
              "Nucleus sampling: keep the smallest set of codes whose probability adds up to p. 1.0 = no cut-off."),
    "repetition_penalty": ("Repetition penalty", float, 1.0, 2.0, 0.01, 2,
                           "Discourages repeating the same codes (stutters, loops). Too high can sound unnatural."),
    "do_sample": ("Sampling", bool, 0, 0, 0, 0, "Off = greedy decoding (deterministic, often flat)."),
    "subtalker_temperature": ("Temperature", float, 0.05, 2.0, 0.05, 2,
                              "Sub-talker = the stage that adds the fine acoustic detail (timbre, texture). Higher = "
                              "livelier texture, lower = smoother."),
    "subtalker_top_k": ("Top-k", int, 1, 500, 1, 0, "Sub-talker: sample only from the k most likely fine codes."),
    "subtalker_top_p": ("Top-p", float, 0.05, 1.0, 0.05, 2, "Sub-talker nucleus sampling threshold."),
    "subtalker_dosample": ("Sampling", bool, 0, 0, 0, 0, "Sub-talker sampling on/off (off = deterministic detail)."),
    "max_new_tokens": ("Max new tokens", int, 256, 8192, 256, 0,
                       "Upper limit per sentence (12.5 tokens = 1 s). Too low truncates speech."),
}
GROUPS = (("Delivery · main sampling", ("temperature", "top_k", "top_p", "repetition_penalty", "do_sample")),
          ("Texture · sub-talker", ("subtalker_temperature", "subtalker_top_k", "subtalker_top_p", "subtalker_dosample")),
          ("Length limit", ("max_new_tokens",)))


def model_defaults() -> dict:
    try:
        d = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
        return {k: d.get(k, v) for k, v in FALLBACK.items()}
    except (OSError, ValueError):
        return dict(FALLBACK)


def _spin(lo, hi, step, dec, special: str | None = None):
    """Spin box; with `special`, one extra step below `lo` shows that text and means "not set" (None)."""
    if dec == 0 and step >= 1 and float(lo).is_integer():
        c = QSpinBox(); c.setRange(int(lo) - (1 if special else 0), int(hi)); c.setSingleStep(int(step))
    else:
        c = QDoubleSpinBox(); c.setDecimals(dec); c.setRange(lo - (step if special else 0), hi); c.setSingleStep(step)
    if special:
        c.setSpecialValueText(special)
    return c


class ExpertPanel(QWidget):
    changed = Signal()
    open_mastering = Signal()
    preset_selected = Signal(dict)          # settings of the chosen preset: base style, voice, params, post, accent
    post_apply = Signal()                   # apply post-processing to the current project
    post_ab = Signal()                      # A/B: original take ⇄ processed, current sentence
    unit_apply = Signal(int, dict)          # sentence index, {"post": {...}, "gen": {...}}
    alternatives = Signal(int)              # generate N alternative takes for the selected sentence(s)
    accent_requested = Signal(str)          # add experimental accent takes for the selected sentence(s)

    def __init__(self, user_presets: UserPresets | None = None):
        super().__init__()
        self.defaults = model_defaults()
        self.store = user_presets
        self.snapshot = lambda: {}          # mainwindow: {"base": style id, "voice": voice id}
        self.w: dict[str, QWidget] = {}
        self.pw: dict[str, QWidget] = {}
        self.uw: dict[str, QWidget] = {}
        self.unit: dict | None = None
        self.has_project = False
        self.unit_kind = "sentence"
        inner = QWidget()
        v = QVBoxLayout(inner)
        self.style_info = QLabel("Style: –"); self.style_info.setObjectName("muted"); self.style_info.setWordWrap(True)
        v.addWidget(self.style_info)

        # ---------- presets ----------
        g = QGroupBox("Voice preset"); gv = QVBoxLayout(g)
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("🔒 = factory / approved preset (protected). Choosing a preset sets the style, "
                                     "voice, model settings, post-processing and accent it stores.")
        self.preset_combo.activated.connect(self._preset_chosen)
        gv.addWidget(self.preset_combo)
        row = QGridLayout(); row.setSpacing(4); self.pb = {}
        for n, (k, t, tip) in enumerate((("save_as", "Save as…", "Save the current settings as a new custom preset"),
                          ("save", "Save", "Overwrite this custom preset with the current settings"),
                          ("dup", "Duplicate", "Copy this preset (factory presets can be duplicated, not changed)"),
                          ("rename", "Rename…", "Rename this custom preset"),
                          ("delete", "Delete", "Delete this custom preset (factory presets are protected)"))):
            b = QPushButton(t); b.setToolTip(tip); b.clicked.connect(lambda _=False, kk=k: self._preset_op(kk))
            b.setMinimumWidth(0); row.addWidget(b, n // 3, n % 3); self.pb[k] = b
        gv.addLayout(row)
        self.b_original = QPushButton("Reset to original settings")
        self.b_original.setToolTip("Model defaults, no post-processing, original Signature accent — the approved "
                                   "configuration. Does not change takes already made.")
        self.b_original.clicked.connect(self.reset_original)
        gv.addWidget(self.b_original)
        v.addWidget(g)

        # ---------- accent ----------
        g = QGroupBox("Accent"); gv = QVBoxLayout(g)
        self.accent_combo = QComboBox()
        for k, a in ACCENTS.items():
            self.accent_combo.addItem(a["name"], k)
        self.accent_combo.setToolTip("Original = your voice's own accent. American / British are EXPERIMENTAL "
                                     "conversions (VoiceDesign → OpenVoice): native accent, but only part of the "
                                     "speaker's identity.")
        self.accent_combo.currentIndexChanged.connect(self._accent_changed)
        gv.addWidget(self.accent_combo)
        self.accent_note = QLabel(); self.accent_note.setWordWrap(True); self.accent_note.setObjectName("muted")
        gv.addWidget(self.accent_note)
        self.b_accent = QPushButton("Add accent takes for selected sentences")
        self.b_accent.setToolTip("Adds one experimental take per selected sentence (Takes tab). They are never "
                                 "selected automatically and never replace a take: compare and choose yourself.")
        self.b_accent.clicked.connect(lambda: self.accent_requested.emit(self.accent()))
        gv.addWidget(self.b_accent)
        v.addWidget(g)

        # ---------- model controls ----------
        head = QLabel("AI GENERATION — sent to the voice model; changes how new takes are generated")
        head.setObjectName("section"); head.setWordWrap(True); v.addWidget(head)
        self.sliders: dict[str, QSlider] = {}
        for title, keys in GROUPS:
            g = QGroupBox(title); f = self._form(g); self._fold(g, open_=title.startswith("Delivery"))
            for k in keys:
                label, kind, lo, hi, step, dec, help_ = SPEC[k]
                if kind is bool:
                    c = QCheckBox("on"); c.toggled.connect(self._changed)
                else:
                    c = _spin(lo, hi, step, dec); c.valueChanged.connect(self._changed)
                c.setToolTip(f"{help_}\nPreset default: {self.defaults[k]}")
                f.addRow(label, self._row(k, c, lo, hi, step, dec, kind, lambda key=k: self._set(key, self.defaults[key]),
                                          f"Reset to preset default ({self.defaults[k]})", self.sliders))
                self.w[k] = c
            v.addWidget(g)

        # ---------- audio post-processing ----------
        head = QLabel("AUDIO POST-PROCESSING — after generation; the model and the takes are not changed")
        head.setObjectName("section"); head.setWordWrap(True); v.addWidget(head)
        g = QGroupBox("Voice processing"); f = self._form(g); self._fold(g)
        self.psliders: dict[str, QSlider] = {}
        for k in ("speed", "pitch_st", "gain_db"):
            label, lo, hi, step, dec, unit, help_ = postfx.SPEC[k]
            c = _spin(lo, hi, step, dec); c.setSuffix(f" {unit}" if unit != "×" else "×")
            c.setToolTip(f"{help_}\nDefault: {postfx.DEFAULTS[k]}"); c.valueChanged.connect(self._post_changed)
            f.addRow(label, self._row(k, c, lo, hi, step, dec, float, lambda key=k: self._pset(key, postfx.DEFAULTS[key]),
                                      f"Reset ({postfx.DEFAULTS[k]})", self.psliders))
            self.pw[k] = c
        for k, special in (("trim_db", "off"), ("sentence_pause_s", "preset"), ("paragraph_pause_s", "= sentence"),
                           ("section_pause_s", "off")):
            label, lo, hi, step, dec, unit, help_ = postfx.SPEC[k]
            c = _spin(lo, hi, step, dec, special); c.setSuffix(f" {unit}")
            c.setToolTip(f"{help_}\n'{special}' = default."); c.valueChanged.connect(self._post_changed)
            r = QToolButton(); r.setText("↺"); r.setToolTip(f"Reset ({special})")
            r.clicked.connect(lambda _=False, cc=c: cc.setValue(cc.minimum()))
            row = QHBoxLayout(); row.addWidget(c, 1); row.addWidget(r)
            f.addRow(label, row); self.pw[k] = c
        self.b_post_apply = QPushButton("Apply to project")
        self.b_post_apply.setToolTip("Process the current project's takes with these settings and lay out the Voice "
                                     "track again (one undo step). Original takes are kept; new generations use these "
                                     "settings automatically.")
        self.b_post_apply.clicked.connect(self.post_apply.emit)
        self.b_post_ab = QPushButton("A/B ⇄")
        self.b_post_ab.setToolTip("Current sentence: switch between the original take and the processed version at the "
                                  "same position (not loudness-matched).")
        self.b_post_ab.clicked.connect(self.post_ab.emit)
        b0 = QPushButton("Defaults"); b0.setToolTip("All post-processing back to defaults (nothing processed)")
        b0.clicked.connect(lambda: self.set_post({}))
        row = QGridLayout(); row.setSpacing(4)
        row.addWidget(self.b_post_apply, 0, 0, 1, 2); row.addWidget(self.b_post_ab, 1, 0); row.addWidget(b0, 1, 1)
        f.addRow(row)
        self.post_status = QLabel(); self.post_status.setWordWrap(True); f.addRow(self.post_status)
        v.addWidget(g)
        post = QGroupBox("Mastering (timeline mix)"); self._fold(post, open_=False)
        pv = QVBoxLayout(post)
        self.post_info = QLabel("Mastering preset: –"); self.post_info.setWordWrap(True)
        pnote = QLabel("Loudness, EQ and limiting are applied by mastering to the timeline mix.")
        pnote.setObjectName("muted"); pnote.setWordWrap(True)
        pb = QPushButton("Open Mastering…"); pb.clicked.connect(self.open_mastering.emit)
        pv.addWidget(self.post_info); pv.addWidget(pnote); pv.addWidget(pb)
        v.addWidget(post)

        # ---------- sentence delivery ----------
        g = QGroupBox("Sentence delivery"); f = self._form(g); self._fold(g)
        self.unit_label = QLabel("Select a sentence in the Takes tab."); self.unit_label.setWordWrap(True)
        self.unit_label.setObjectName("muted"); f.addRow(self.unit_label)
        for k in ("speed", "pitch_st", "gain_db", "pause_after_s"):
            label, lo, hi, step, dec, unit, help_ = postfx.SPEC[k]
            c = _spin(lo, hi, step, dec, "project"); c.setSuffix(f" {unit}" if unit != "×" else "×")
            c.setToolTip(f"{help_}\nThis sentence only. 'project' = use the project setting.")
            f.addRow(label, c); self.uw[k] = c
        for k in ("temperature", "top_p"):
            label, _kind, lo, hi, step, dec, help_ = SPEC[k]
            c = _spin(lo, hi, step, dec, "project")
            c.setToolTip(f"AI generation, this sentence only (used by its new takes and alternatives).\n{help_}")
            f.addRow(f"{label} (AI)", c); self.uw[k] = c
        row = QHBoxLayout()
        self.b_unit_apply = QPushButton("Apply to sentence")
        self.b_unit_apply.setToolTip("Store these settings for the selected sentence (one undo step). Audio settings "
                                     "apply at once; AI settings apply to its next takes.")
        self.b_unit_apply.clicked.connect(self._unit_apply)
        b_clear = QPushButton("Clear"); b_clear.setToolTip("Back to the project settings for this sentence")
        b_clear.clicked.connect(lambda: [c.setValue(c.minimum()) for c in self.uw.values()])
        row.addWidget(self.b_unit_apply, 1); row.addWidget(b_clear); f.addRow(row)
        row = QHBoxLayout()
        self.alt_count = QSpinBox(); self.alt_count.setRange(1, 5); self.alt_count.setValue(3); self.alt_count.setPrefix("× ")
        self.alt_count.setToolTip("Number of alternative takes (each uses the next seed)")
        self.b_alt = QPushButton("Generate alternatives")
        self.b_alt.setToolTip("New takes of the selected sentence(s) to compare in the Takes tab (A/B at equal "
                              "loudness). The take in use only changes when you choose another.")
        self.b_alt.clicked.connect(lambda: self.alternatives.emit(self.alt_count.value()))
        row.addWidget(self.alt_count); row.addWidget(self.b_alt, 1); f.addRow(row)
        v.addWidget(g)

        g = QGroupBox("Regeneration limits"); f = self._form(g); self._fold(g, open_=False)
        g.setToolTip("Used by Inspector › Regenerate Flagged")
        self.regen = {}
        for k, label, lo, hi, d, tip in (
                ("max_attempts", "Max attempts per sentence", 1, 10, 3, "Rounds of Regenerate Flagged (each round "
                 "inspects the new takes before the next)"),
                ("max_total", "Max takes per round", 1, 50, 8, "Upper bound on new takes in one round"),
                ("max_errors", "Error threshold", 0, 10, 0, "A sentence is flagged when its take has more errors "
                 "than this")):
            c = QSpinBox(); c.setRange(lo, hi); c.setValue(d); c.setToolTip(tip)
            f.addRow(label, c); self.regen[k] = c
        v.addWidget(g)
        lang = QLabel("Language: English (other model languages are untested with this voice)")
        lang.setObjectName("muted"); lang.setWordWrap(True); v.addWidget(lang)
        self.engine = QLabel("Engine: –"); self.engine.setObjectName("muted"); self.engine.setWordWrap(True)
        v.addWidget(self.engine)
        self.reset_all = QPushButton("Reset AI settings to preset"); self.reset_all.clicked.connect(self.reset)
        v.addWidget(self.reset_all)
        self.status = QLabel(); self.status.setWordWrap(True); v.addWidget(self.status)
        note = QLabel("No emotion sliders: the Base model has no emotion input. Expression comes from punctuation, "
                      "sampling, pacing and choosing the best take. Speed and pitch are audio processing, not model "
                      "controls.")
        note.setObjectName("muted"); note.setWordWrap(True); v.addWidget(note)
        v.addStretch(1)
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(inner)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)     # content reflows to the panel width instead
        sa.setFrameShape(QScrollArea.NoFrame)
        QVBoxLayout(self).addWidget(sa)
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.reset()
        self.set_post({})
        for g, open_ in self._folds.values():
            if not open_:
                g.setChecked(False)
        self._accent_changed()
        self.set_unit(None)
        self.fill_presets()

    # ---------- building helpers ----------
    fold_changed = Signal(str, bool)        # group title, open

    def _fold(self, g: QGroupBox, open_: bool = True):
        """Collapsible group: click its title. Only the view folds; values and behaviour are unchanged."""
        if not hasattr(self, "_folds"):
            self._folds, self._hidden = {}, {}
        title = g.title()
        self._folds[title] = (g, open_)
        g.setObjectName("fold")
        g.setCheckable(True); g.setChecked(True)
        g.setTitle(f"▾  {title}")
        g.setToolTip((g.toolTip() + "\n" if g.toolTip() else "") + "Click the title to show or hide this group.")
        g.toggled.connect(lambda on, gg=g, t=title: self._fold_toggled(gg, t, on))

    def _fold_toggled(self, g: QGroupBox, title: str, on: bool):
        g.setTitle(f"{'▾' if on else '▸'}  {title}")
        g.setFlat(not on)                       # folded: just the title line, no empty frame
        g.setMaximumHeight(16777215 if on else g.fontMetrics().height() + 8)
        kids = [c for c in g.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)]
        if on:
            for c in self._hidden.pop(title, []):
                c.setVisible(True)
        else:
            shown = [c for c in kids if c.isVisibleTo(g) or not c.isHidden()]
            self._hidden[title] = [c for c in shown if not c.isHidden()]
            for c in self._hidden[title]:
                c.setVisible(False)
        self.fold_changed.emit(title, on)

    def set_folds(self, closed: set[str]):
        """Restore which groups are folded (titles)."""
        for t, (g, _o) in self._folds.items():
            g.setChecked(t not in closed)

    def folds_closed(self) -> set[str]:
        return {t for t, (g, _o) in self._folds.items() if not g.isChecked()}
    @staticmethod
    def _form(g):
        f = QFormLayout(g)
        f.setRowWrapPolicy(QFormLayout.WrapLongRows)       # label above the control when the panel is narrow
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return f

    @staticmethod
    def _row(k, c, lo, hi, step, dec, kind, reset, reset_tip, sliders):
        r = QToolButton(); r.setText("↺"); r.setToolTip(reset_tip); r.clicked.connect(lambda _=False: reset())
        row = QHBoxLayout()
        if kind is not bool:              # slider for feel + spin box for the exact value
            scale = 10 ** dec
            sl = QSlider(Qt.Horizontal); sl.setRange(int(round(lo * scale)), int(round(hi * scale)))
            sl.setSingleStep(max(1, int(round(step * scale)))); sl.setToolTip(c.toolTip())
            sl.valueChanged.connect(lambda iv, cc=c, sc=scale, kd=kind:
                                    cc.setValue(kd(iv / sc) if kd is float else int(iv)))
            c.valueChanged.connect(lambda val, ss=sl, sc=scale: (ss.blockSignals(True), ss.setValue(int(round(val * sc))),
                                                                  ss.blockSignals(False)))
            c.setFixedWidth(92)
            sl.setMinimumWidth(40)
            row.addWidget(sl, 1)
            sliders[k] = sl
        row.addWidget(c, 0 if kind is not bool else 1); row.addWidget(r)
        return row

    # ---------- model params ----------
    def _set(self, k, val):
        c = self.w[k]
        c.setChecked(bool(val)) if isinstance(c, QCheckBox) else c.setValue(val)

    def _get(self, k):
        c = self.w[k]
        return c.isChecked() if isinstance(c, QCheckBox) else c.value()

    def reset(self):
        for k, val in self.defaults.items():
            self._set(k, val)
        self._changed()

    def regen_bounds(self) -> dict:
        return {k: c.value() for k, c in self.regen.items()}

    def params(self) -> dict:
        out = {}
        for k, d in self.defaults.items():
            v = self._get(k)
            same = (round(v, 6) == round(d, 6)) if isinstance(d, float) else v == d
            if not same:
                out[k] = v
        return out

    def set_params(self, params: dict):
        for k, val in self.defaults.items():
            self._set(k, (params or {}).get(k, val))
        self._changed()

    def _changed(self, *_):
        p = self.params()
        if p:
            self.status.setText(f"Custom AI settings ({len(p)}): new takes will differ from the approved preset. "
                                "Approved takes are never touched.")
            self.status.setObjectName("badge_warn")
        else:
            self.status.setText("AI settings at model defaults: approved presets reproduce exactly.")
            self.status.setObjectName("badge_ok")
        self.status.style().polish(self.status)
        self._update_preset_buttons()
        self.changed.emit()

    # ---------- post-processing ----------
    def _pset(self, k, val):
        c = self.pw[k]
        c.setValue(c.minimum() if val is None else val)

    def set_post(self, post: dict | None):
        p = postfx.normalize(post or {})
        for k, c in self.pw.items():
            c.blockSignals(True); self._pset(k, p[k]); c.blockSignals(False)
            if k in self.psliders:
                sl = self.psliders[k]; sl.blockSignals(True)
                sl.setValue(int(round(c.value() * 10 ** c.decimals()))); sl.blockSignals(False)
        self._post_changed()

    def post(self) -> dict:
        out = {}
        for k, c in self.pw.items():
            v = c.value()
            if postfx.DEFAULTS[k] is None:
                out[k] = None if v == c.minimum() else round(float(v), 4)
            else:
                out[k] = round(float(v), 4)
        return postfx.compact(out)

    project_post: dict = {}

    def _post_changed(self, *_):
        p = self.post()
        pending = self.has_project and p != postfx.compact(self.project_post)
        if not p:
            txt = "No post-processing: the generated takes are used exactly as made."
        else:
            txt = "Processing: " + ", ".join(f"{postfx.SPEC[k][0].lower()} {v}" for k, v in p.items()) + \
                  ". New generations use it automatically."
        if pending:
            txt += " Not yet applied to this project."
        self.post_status.setText(txt)
        self.post_status.setObjectName("badge_warn" if pending else "badge_ok")
        self.post_status.style().polish(self.post_status)
        self.b_post_apply.setEnabled(self.has_project and pending)
        self.b_post_ab.setEnabled(self.has_project and bool(self.project_post or (self.unit or {}).get("post")))
        for k in ("sentence_pause_s", "paragraph_pause_s", "section_pause_s"):
            self.pw[k].setEnabled(self.unit_kind == "sentence")
        self._update_preset_buttons()
        self.changed.emit()

    def set_project(self, info: dict | None, reset_controls: bool = False):
        """The current generation project (or None). reset_controls: show the project's own settings."""
        self.has_project = bool(info and info.get("units"))
        self.project_post = postfx.compact((info or {}).get("post") or {})
        self.unit_kind = (info or {}).get("unit", self.unit_kind)
        if reset_controls:
            self.set_post(self.project_post)
        else:
            self._post_changed()
        self.b_accent.setEnabled(self.has_project and self.accent() != ORIGINAL)
        self.b_alt.setEnabled(self.has_project)

    # ---------- sentence delivery ----------
    def set_unit(self, unit: dict | None):
        self.unit = unit
        on = unit is not None
        for c in self.uw.values():
            c.setEnabled(on)
            c.blockSignals(True); c.setValue(c.minimum()); c.blockSignals(False)
        self.b_unit_apply.setEnabled(on)
        if not on:
            self.unit_label.setText("Select a sentence in the Takes tab.")
            return
        self.unit_label.setText(f"Sentence {unit['index'] + 1}: {unit['text'][:90]}"
                                f"{'…' if len(unit['text']) > 90 else ''}")
        for src in ((unit.get("post") or {}), (unit.get("gen") or {})):
            for k, val in src.items():
                if k in self.uw:
                    self.uw[k].setValue(val)
        self.uw["pause_after_s"].setEnabled(self.unit_kind == "sentence")
        self._post_changed()

    def unit_delivery(self) -> dict:
        def val(k):
            c = self.uw[k]
            return None if c.value() == c.minimum() else round(float(c.value()), 4)
        return {"post": {k: val(k) for k in ("speed", "pitch_st", "gain_db", "pause_after_s") if val(k) is not None},
                "gen": {k: val(k) for k in ("temperature", "top_p") if val(k) is not None}}

    def _unit_apply(self):
        if self.unit is not None:
            self.unit_apply.emit(self.unit["index"], self.unit_delivery())

    # ---------- accent ----------
    def accent(self) -> str:
        return self.accent_combo.currentData() or ORIGINAL

    def set_accent(self, a: str | None):
        i = self.accent_combo.findData(a or ORIGINAL)
        self.accent_combo.setCurrentIndex(max(0, i))

    def _accent_changed(self, *_):
        a = self.accent()
        if a == ORIGINAL:
            self.accent_note.setText("Your voice's own accent. Generation always uses it.")
        else:
            self.accent_note.setText("EXPERIMENTAL — VoiceDesign speaks the sentence with a native accent, then OpenVoice "
                                     "converts it towards your voice (watermarked). Similarity is lower than the "
                                     "original voice. Takes are added for comparison only; the original is never "
                                     "replaced automatically.")
        self.b_accent.setEnabled(self.has_project and a != ORIGINAL)
        self._update_preset_buttons()
        self.changed.emit()

    # ---------- presets ----------
    def settings(self) -> dict:
        return {**self.snapshot(), "params": self.params(), "post": self.post(), "accent": self.accent()}

    def apply_settings(self, d: dict):
        self.set_params(d.get("params") or {})
        self.set_post(d.get("post") or {})
        self.set_accent(d.get("accent"))

    def reset_original(self):
        self.apply_settings({})

    def fill_presets(self, select: str | None = None):
        if self.store is None:
            self.preset_combo.setEnabled(False)
            return
        cur = select or self.preset_combo.currentData()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for k, f in self.store.factory.items():
            self.preset_combo.addItem(f"🔒 {f.get('name') or k.replace('_', ' ').title()}", k)
        for k, d in sorted(self.store.items.items(), key=lambda kv: kv[1]["name"].casefold()):
            self.preset_combo.addItem(d["name"], k)
        i = self.preset_combo.findData(cur)
        self.preset_combo.setCurrentIndex(max(0, i))
        self.preset_combo.blockSignals(False)
        self._update_preset_buttons()

    def select_factory(self, style: str):
        """The style chosen in the left panel: show its factory entry unless a custom preset based on it is chosen."""
        if self.store is None:
            return
        cur = self.preset_combo.currentData()
        if cur in self.store.items and self.store.items[cur]["base"] == style:
            return
        self.fill_presets(style)

    def _preset_chosen(self, *_):
        pid = self.preset_combo.currentData()
        if pid is None or self.store is None:
            return
        d = self.store.get(pid)
        self.apply_settings(d)
        self.preset_selected.emit(dict(d))

    def _update_preset_buttons(self):
        if self.store is None or not hasattr(self, "pb"):
            return
        pid = self.preset_combo.currentData()
        own = pid in self.store.items
        self.pb["save"].setEnabled(own and self._dirty(pid))
        self.pb["rename"].setEnabled(own)
        self.pb["delete"].setEnabled(own)
        self.pb["dup"].setEnabled(pid is not None)

    def _dirty(self, pid) -> bool:
        d = self.store.items.get(pid) or {}
        s = self.settings()
        return bool(any(d.get(k) != s.get(k) for k in ("params", "post", "accent")) or
                    (s.get("base") and d.get("base") != s["base"]) or (s.get("voice") and d.get("voice") != s["voice"]))

    def _preset_op(self, op: str):
        st, pid = self.store, self.preset_combo.currentData()
        try:
            if op == "save_as":
                name, ok = QInputDialog.getText(self, "Save preset", "Name for the new custom preset:")
                if ok:
                    self.fill_presets(st.create(name, self.settings()))
            elif op == "save":
                st.update(pid, self.settings())
            elif op == "dup":
                self.fill_presets(st.duplicate(pid))
            elif op == "rename":
                name, ok = QInputDialog.getText(self, "Rename preset", "New name:", text=st.items[pid]["name"])
                if ok:
                    st.rename(pid, name); self.fill_presets(pid)
            elif op == "delete":
                if QMessageBox.question(self, "Delete preset", f"Delete the custom preset "
                                        f"'{st.items[pid]['name']}'? Takes and projects are not affected.") \
                        == QMessageBox.Yes:
                    st.delete(pid); self.fill_presets()
        except PresetError as e:
            QMessageBox.warning(self, "Preset", str(e))
        self._update_preset_buttons()

    # ---------- info ----------
    def set_style(self, meta: dict | None):
        if not meta:
            self.style_info.setText("Style: –")
            return
        self.unit_kind = meta.get("unit", self.unit_kind)
        if meta.get("unit") == "sentence":
            d = f"paced per sentence, pause {meta.get('pause_s')} s, silence trim on; seed {meta.get('seed')} + sentence index"
        else:
            d = f"single pass (whole script at once); seed {meta.get('seed')}"
        self.style_info.setText(f"Style: {meta.get('name')} — {d}. New takes use the next seed (+1000 per attempt).")
        m = meta.get("mastering") or {}
        self.post_info.setText(f"Mastering preset for this style: <b>{m.get('preset', '–')}</b> "
                               f"({m.get('channels', 'stereo')})")
        self._post_changed()

    def set_engine(self, mode: str | None):
        self.engine.setText(f"Engine: {'stock (fallback)' if mode == 'stock' else 'optimised'} — change in Tools menu")
