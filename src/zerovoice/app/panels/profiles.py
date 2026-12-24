"""Phase 6M-A/B: favourites bar (15 slots) and Voice Profile Manager.

Both are views on the existing stores: custom/factory profiles = UserPresets (Phase 6B), voice identities and
performances = voices.list_voices (Phase 6B / 6L-F). Loading a profile only changes the controls; it never generates,
regenerates or changes a project's audio.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

from ...user_presets import SLOTS, VOICE_REF, PresetError

LOCK = "🔒 "


def slot_label(i: int) -> str:
    return f"{i + 1:02d}"


class FavoritesBar(QWidget):
    """Collapsible favourites section: 15 slots (5 x 3), the Original Signature button, the active profile status
    and the four profile actions. Styling: theme.py (#favslot, #favsig, #profaction, #profile_status)."""
    select = Signal(str)            # profile reference
    signature = Signal()            # the original Signature Voice (always available, not a slot)
    save_new = Signal()
    update = Signal()
    manage = Signal()
    assign = Signal(int)            # put the active profile into this slot
    collapsed_changed = Signal(bool)

    def __init__(self, store):
        super().__init__()
        self.store = store
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        head = QHBoxLayout(); head.setSpacing(4)
        self.b_toggle = QToolButton(); self.b_toggle.setObjectName("favheader"); self.b_toggle.setCheckable(True)
        self.b_toggle.setChecked(True); self.b_toggle.setText("▾ FAVORITES")
        self.b_toggle.setToolTip("Show or hide the favourite slots (more room for the script).")
        self.b_toggle.toggled.connect(self._toggle)
        self.b_sig = QToolButton(); self.b_sig.setObjectName("favsig"); self.b_sig.setCheckable(True)
        self.b_sig.setText("★ Original Signature")
        self.b_sig.setToolTip("The original voice with its original settings — always available, "
                              "independent of the 15 favourites.")
        self.b_sig.clicked.connect(self.signature)
        head.addWidget(self.b_toggle); head.addStretch(1); head.addWidget(self.b_sig)
        v.addLayout(head)
        self.body = QWidget()
        b = QVBoxLayout(self.body); b.setContentsMargins(0, 0, 0, 0); b.setSpacing(4)
        g = QGridLayout(); g.setHorizontalSpacing(4); g.setVerticalSpacing(4)
        self.slots = []
        for i in range(SLOTS):
            s = QToolButton(); s.setObjectName("favslot"); s.setText(slot_label(i)); s.setCheckable(True)
            s.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed); s.setMinimumWidth(30)
            s.setContextMenuPolicy(Qt.CustomContextMenu)
            s.clicked.connect(lambda _=False, i=i: self._clicked(i))
            s.customContextMenuRequested.connect(lambda _pos, i=i: self.menu(i).exec(self.slots[i].mapToGlobal(_pos)))
            self.slots.append(s)
            g.addWidget(s, i // 5, i % 5)
        b.addLayout(g)
        box = QFrame(); box.setObjectName("profile_status")
        h = QHBoxLayout(box); h.setContentsMargins(6, 3, 6, 3); h.setSpacing(6)
        self.dot = QLabel("●"); self.dot.setStyleSheet("color: #2DD4BF;")
        h.addWidget(self.dot)
        self.active = QLabel("No profile selected"); self.active.setObjectName("profile_active")
        self.active.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.state = QLabel(""); self.state.setObjectName("profile_saved")
        self.active.installEventFilter(self)
        h.addWidget(self.active, 1); h.addWidget(self.state)
        b.addWidget(box)
        row = QGridLayout(); row.setSpacing(4)
        self.b_new = QToolButton(); self.b_new.setText("Save as New")
        self.b_new.setToolTip("Save the current settings as a new custom profile.")
        self.b_upd = QToolButton(); self.b_upd.setText("Update Profile")
        self.b_upd.setToolTip("Save the current settings into the active custom profile (protected ones cannot be).")
        self.b_fav = QToolButton(); self.b_fav.setText("Assign Favorite ▾"); self.b_fav.setPopupMode(QToolButton.InstantPopup)
        self.b_fav.setToolTip("Put the active profile into a favourite slot.")
        m = QMenu(self.b_fav)
        for i in range(SLOTS):
            m.addAction(f"Slot {slot_label(i)}", lambda i=i: self.assign.emit(i))
        self.b_fav.setMenu(m)
        self.b_man = QToolButton(); self.b_man.setText("Manage Profiles…")
        self.b_man.setToolTip("Voice Profile Manager: browse, preview, duplicate, rename, delete, favourites, default.")
        for btn, sig in ((self.b_new, self.save_new), (self.b_upd, self.update), (self.b_man, self.manage)):
            btn.clicked.connect(sig)
        for n, btn in enumerate((self.b_new, self.b_upd, self.b_fav, self.b_man)):
            btn.setObjectName("profaction"); btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setMinimumWidth(60)
            row.addWidget(btn, n // 2, n % 2)
        b.addLayout(row)
        v.addWidget(self.body)
        self.active_ref, self._name, self._dirty = None, None, False
        self.refresh()

    _full = "No profile selected"

    def _elide(self):
        w = max(20, self.active.width())
        self.active.setText(self.active.fontMetrics().elidedText(self._full, Qt.ElideRight, w))

    def eventFilter(self, obj, e):
        if obj is self.active and e.type() == QEvent.Resize:
            self._elide()
        return False

    def _toggle(self, shown: bool):
        self.body.setVisible(shown)
        self.b_toggle.setText(("▾" if shown else "▸") + " FAVORITES")
        self.collapsed_changed.emit(not shown)

    def set_collapsed(self, collapsed: bool):
        self.b_toggle.setChecked(not collapsed)

    def _clicked(self, i):
        ref = self.store.favorites[i]
        if ref:
            self.select.emit(ref)
        else:
            self.slots[i].setChecked(False)
            self.menu(i).exec(self.slots[i].mapToGlobal(self.slots[i].rect().bottomLeft()))
        self.refresh()

    def menu(self, i) -> QMenu:
        m = QMenu(self)
        ref = self.store.favorites[i]
        a = m.addAction("Assign the active profile here", lambda: self.assign.emit(i))
        a.setEnabled(bool(self.active_ref) and self.active_ref != "signature")
        if ref:
            m.addAction("Clear slot", lambda: self._edit(lambda: self.store.set_favorite(i, None)))
            mv = m.addMenu("Move to slot")
            for j in range(SLOTS):
                if j != i:
                    mv.addAction(slot_label(j) + (f"  ({self.store.ref_name(self.store.favorites[j])})"
                                                  if self.store.favorites[j] else ""),
                                 lambda j=j: self._edit(lambda: self.store.move_favorite(i, j)))
        return m

    def _edit(self, fn):
        try:
            fn()
        except PresetError as e:
            QMessageBox.warning(self, "Favourites", str(e))
        self.refresh()

    def refresh(self):
        for i, s in enumerate(self.slots):
            ref = self.store.favorites[i]
            name = self.store.ref_name(ref)
            s.setToolTip(f"{slot_label(i)} · {name}" + ("  (protected)" if ref and self.store.is_protected(ref) else "")
                         if name else f"{slot_label(i)} · empty — click to assign the active profile")
            if s.property("filled") != bool(name):
                s.setProperty("filled", bool(name)); s.style().unpolish(s); s.style().polish(s)
            s.setChecked(bool(ref) and ref == self.active_ref)
        self.b_sig.setChecked(self.active_ref == "signature")

    def set_state(self, ref: str | None, name: str | None, dirty: bool, can_update: bool):
        self.active_ref = ref
        if (name, dirty) != (self._name, self._dirty) or not self.active.toolTip():
            self._name, self._dirty = name, dirty
            prot = ref == "signature" or (bool(ref) and self.store.is_protected(ref))
            self._full = (f"🔒 {name}" if prot else name) if name else "No profile selected"
            self.dot.setVisible(bool(name))
            self._elide()
            if ref == "signature":
                tip = ("The original voice with its original settings — built in and protected, not a "
                       "custom profile. To keep changes, use Save as New.")
            else:
                tip = (f"Active profile: {name}" + (" (protected — use Save as New to keep changes)" if prot else "")
                       if name else "Choose a favourite, ★ Original Signature or Manage Profiles…")
            self.active.setToolTip(tip); self.state.setToolTip(tip)
            self.state.setText("Unsaved changes" if dirty else ("Original" if ref == "signature" else "Saved")
                               if name else "")
            self.state.setObjectName("profile_dirty" if dirty else "profile_saved")
            self.state.style().unpolish(self.state); self.state.style().polish(self.state)
        self.b_upd.setEnabled(can_update and dirty)
        self.b_fav.setEnabled(bool(ref) and ref != "signature")
        self.refresh()


class ProfileManager(QDialog):
    load = Signal(str)
    preview = Signal(str)
    new_voice = Signal()
    changed = Signal()
    voices_changed = Signal()

    def __init__(self, store, voices: list[dict], parent=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle("Voice Profile Manager")
        self.resize(560, 520)
        self.store, self.voices, self.settings = store, voices, settings
        v = QVBoxLayout(self)
        self.search = QLineEdit(); self.search.setPlaceholderText("Search profiles…"); self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.fill)
        v.addWidget(self.search)
        self.list = QListWidget(); self.list.currentItemChanged.connect(self._sel)
        self.list.itemDoubleClicked.connect(lambda *_: self._do("load"))
        v.addWidget(self.list, 1)
        self.details = QLabel(""); self.details.setWordWrap(True); self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.details)
        self.b = {}
        grid = QGridLayout(); grid.setSpacing(4)
        for n, (k, label, tip) in enumerate((
                ("load", "Load", "Load all of its settings (nothing is generated; projects are not changed)."),
                ("preview", "Preview", "Speak a short test sentence with this profile's voice and model settings."),
                ("dup", "Duplicate", "Copy into a new custom profile (works for protected ones too)."),
                ("rename", "Rename", "Rename a custom profile."),
                ("seed", "Seed…", "Set the generation seed of a custom profile (empty = the style's seed)."),
                ("delete", "Delete", "Delete a custom profile. Existing projects keep their settings."),
                ("default", "Set Default", "Load this profile automatically when the app starts (new projects)."),
                ("new_voice", "New Voice…", "Create a voice profile from your own authorized recording (consent "
                                            "record required)."),
                ("import", "Import…", "Import profiles from a .zvprofile file (preview first; nothing is generated)."),
                ("export", "Export…", "Save custom profiles to one portable .zvprofile file (recordings are never "
                                      "included)."))):
            b = QPushButton(label); b.setToolTip(tip); b.clicked.connect(lambda _=False, k=k: self._do(k))
            self.b[k] = b; grid.addWidget(b, n // 4, n % 4)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.slot = QComboBox()
        for i in range(SLOTS):
            self.slot.addItem(slot_label(i), i)
        self.b["assign"] = QPushButton("Assign to Favourite"); self.b["assign"].clicked.connect(lambda: self._do("assign"))
        row.addWidget(QLabel("Favourite slot")); row.addWidget(self.slot); row.addWidget(self.b["assign"]); row.addStretch(1)
        close = QPushButton("Close"); close.clicked.connect(self.accept); row.addWidget(close)
        v.addLayout(row)
        self.fill()

    def entries(self) -> list[tuple[str, str, str, bool]]:
        """(section, reference, name, protected) for everything selectable."""
        out = []
        for vc in self.voices:
            sec = "Signature voices" if vc.get("kind") == "factory" or vc.get("default") else "Voice profiles"
            out.append((sec, VOICE_REF + vc["id"], vc["name"], True))
        for k in self.store.factory:
            out.append(("Factory presets", k, self.store.get(k)["name"], True))
        for k, d in sorted(self.store.items.items(), key=lambda kv: kv[1]["name"].casefold()):
            out.append(("Custom profiles", k, d["name"], False))
        return out

    def fill(self, *_):
        q = self.search.text().strip().casefold()
        cur = self.current()
        self.list.clear()
        last = None
        for sec, ref, name, prot in self.entries():
            if q and q not in name.casefold() and q not in sec.casefold():
                continue
            if sec != last:
                h = QListWidgetItem(sec.upper()); h.setFlags(Qt.NoItemFlags); self.list.addItem(h); last = sec
            star = " ★" if ref == self.store.default else ""
            favs = [slot_label(i) for i, r in enumerate(self.store.favorites) if r == ref]
            it = QListWidgetItem(("    " + (LOCK if prot else "") + name + star
                                  + (f"   [{', '.join(favs)}]" if favs else "")))
            it.setData(Qt.UserRole, ref)
            self.list.addItem(it)
            if ref == cur:
                self.list.setCurrentItem(it)
        self._sel()

    def current(self) -> str | None:
        it = self.list.currentItem() if hasattr(self, "list") else None
        return it.data(Qt.UserRole) if it else None

    def select_ref(self, ref: str):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == ref:
                self.list.setCurrentRow(i)

    def _sel(self, *_):
        ref = self.current()
        own = bool(ref) and ref in self.store.items
        for k in ("rename", "seed", "delete"):
            self.b[k].setEnabled(own)
        for k in ("load", "preview", "default", "assign"):
            self.b[k].setEnabled(bool(ref))
        self.b["dup"].setEnabled(bool(ref) and not ref.startswith(VOICE_REF))
        if not ref:
            self.details.setText("")
            return
        d = self.store.resolve(ref)
        if d.get("voice_only"):
            self.details.setText(f"Voice profile <b>{ref[len(VOICE_REF):]}</b> — protected (consent and fingerprint "
                                 "checked on use). Loading it changes only the voice.")
            return
        post = d.get("post") or {}
        bits = [f"style <b>{d.get('base')}</b>", f"voice <b>{d.get('voice') or 'current'}</b>",
                f"accent {d.get('accent')}", f"seed {d.get('seed') if d.get('seed') is not None else 'style'}",
                f"model settings {len(d.get('params') or {}) or 'defaults'}",
                f"audio {', '.join(f'{k}={v}' for k, v in post.items()) or 'neutral'}",
                f"mastering {(d.get('mastering') or {}).get('preset') or 'style'}"]
        self.details.setText(("<b>Protected</b> (duplicate to change) · " if self.store.is_protected(ref) else "")
                             + " · ".join(bits))

    def _do(self, op: str):
        ref, st = self.current(), self.store
        try:
            if op == "new_voice":
                self.new_voice.emit(); return
            if op in ("import", "export"):
                from . import profile_transfer as pt
                if op == "export":
                    pt.export_profiles(self, st, self.settings, ref)
                    return
                rep = pt.import_profiles(self, st, self.settings)
                if rep and rep["voices"]:
                    self.voices_changed.emit()
                ref = next(iter(rep["map"].values()), ref) if rep else ref
            if not ref:
                return
            if op == "load":
                self.load.emit(ref)
            elif op == "preview":
                self.preview.emit(ref)
            elif op == "dup":
                ref = st.duplicate(ref)
            elif op == "rename":
                name, ok = QInputDialog.getText(self, "Rename profile", "New name:", text=st.items[ref]["name"])
                if ok:
                    st.rename(ref, name)
            elif op == "seed":
                cur = st.items[ref].get("seed")
                n, ok = QInputDialog.getInt(self, "Seed", "Generation seed (-1 = the style's seed):",
                                            -1 if cur is None else cur, -1, 2 ** 31 - 1)
                if ok:
                    st.update(ref, {**st.items[ref], "seed": None if n < 0 else n})
            elif op == "delete":
                if QMessageBox.question(self, "Delete profile", f"Delete the custom profile '{st.items[ref]['name']}'?"
                                        "\nExisting projects and their audio are not changed.") != QMessageBox.Yes:
                    return
                st.delete(ref); ref = None
            elif op == "default":
                st.set_default(None if st.default == ref else ref)
            elif op == "assign":
                st.set_favorite(self.slot.currentData(), ref)
        except PresetError as e:
            QMessageBox.warning(self, "Profile", str(e))
        self.fill()
        if ref:
            self.select_ref(ref)
        self.changed.emit()
