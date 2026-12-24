"""Phase 6H-A: the Setup wizard end to end (pytest-qt): detection page, installation modes and dependency handling,
location validation, a real Minimal installation through the Install page, Validation and Finish; then the
maintenance wizard (Uninstall) of that copy. Shortcuts and registry entries go to test names; screenshots are saved to
build\\it\\wizard_screens. Needs the Setup bundle (scripts\\dev\\build_setup.py bundle)."""
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtCore import Qt  # noqa: E402

from zerovoice import components as C  # noqa: E402
from zerovoice.install import wizard as W  # noqa: E402

BUNDLE = ROOT / "build" / "dist" / "ZeroVoice-Setup" / "payload"
SHOTS = ROOT / "build" / "it" / "wizard_screens"
pytestmark = pytest.mark.skipif(not BUNDLE.is_dir(), reason="build the bundle first")


def _args(**kw):
    a = dict(payload=str(BUNDLE), maintenance=False)
    a.update(kw)
    return SimpleNamespace(**a)


def _shot(w, name):
    SHOTS.mkdir(parents=True, exist_ok=True)
    w.grab().save(str(SHOTS / f"{name}.png"))


def test_wizard_install_and_uninstall(qtbot):
    root = ROOT / "build" / "it" / "V4 Wizard Ü"
    if root.exists():
        shutil.rmtree(root)
    w = W.Wizard(_args(), BUNDLE / "app")
    w.components = ["core"]
    qtbot.addWidget(w); w.show()
    assert w.currentId() == W.P_WELCOME and not w.page(W.P_WELCOME).radios["repair"].isVisible()
    _shot(w, "1_welcome")
    w.next()
    sysp = w.page(W.P_SYSTEM)
    assert w.currentId() == W.P_SYSTEM and sysp.table.rowCount() == len(C.ORDER)
    assert all(sysp.table.item(r, 1).text().split()[0] in ("Tested", "Experimental", "Unsupported")
               for r in range(sysp.table.rowCount()))
    _shot(w, "2_system")
    w.next()
    comp = w.page(W.P_COMPONENTS)
    rec = comp.selected()
    assert rec[0] == "core" and set(rec) <= {"core", "gpu", "tts", "whisper"}
    comp.mode_radio["minimal"].setChecked(True)
    assert comp.selected() == ["core"]
    comp.mode_radio["custom"].setChecked(True)
    item = {comp.list.item(i).data(Qt.UserRole): comp.list.item(i) for i in range(comp.list.count())}
    if item["openvoice"].flags() & Qt.ItemIsEnabled:              # supported here: requirements follow automatically
        item["openvoice"].setCheckState(Qt.Checked)
        assert {"gpu", "tts", "openvoice"} <= set(comp.selected())
        item["tts"].setCheckState(Qt.Unchecked)                   # removing a requirement removes its dependents
        assert "openvoice" not in comp.selected() and "tts" not in comp.selected()
    comp.mode_radio["minimal"].setChecked(True)
    comp.list.setCurrentRow(2)
    assert "Without it" in comp.desc.text()
    _shot(w, "3_components")
    w.next()
    loc = w.page(W.P_LOCATIONS)
    assert w.currentId() == W.P_LOCATIONS
    loc.edits["app"].setText(str(root / "Bad|Name"))
    assert not loc.validatePage() and "not allow" in loc.msg.text()   # invalid path blocked with an explanation
    _shot(w, "4_locations_error")
    for k, sub in (("app", "Zero Voice"), ("envs", "Zero Voice/envs"), ("models", "Zero Voice/models"),
                   ("projects", "Daten/Projekte"), ("recordings", "Daten/Aufnahmen"), ("voices", "Daten/Stimmen"),
                   ("cache", "Cache"), ("exports", "Daten/Exporte")):
        loc.edits[k].setText(str(root / sub))
    loc.offline.setChecked(True); loc.pkg.setText(str(ROOT / "cache" / "uv"))
    w.validatePage = lambda: True
    assert loc.validatePage()
    w.options.shortcut_root, w.options.associate = root / "shortcuts", False       # test names only
    w.options.uninstall_key = "ZeroVoiceSetupTestWizard"
    w.next()
    inst = w.page(W.P_INSTALL)
    assert w.currentId() == W.P_INSTALL
    qtbot.waitUntil(lambda: inst.done, timeout=600_000)
    assert inst.ok, inst.log.toPlainText()[-1500:]
    _shot(w, "5_install_done")
    w.next()
    val = w.page(W.P_VALIDATION)
    assert "✔ Application start test" in val.text.text() and "✘" not in val.text.text()
    _shot(w, "6_validation")
    w.next()
    fin = w.page(W.P_FINISH)
    fin.launch.setChecked(False)
    _shot(w, "7_finish")
    app = root / "Zero Voice"
    assert C.install_state(app)["components"] == ["core"]
    w.close()

    # maintenance wizard from the installed copy: Uninstall (user data kept)
    (root / "Daten" / "Projekte" / "mein Projekt.zvproj").write_bytes(b"data")
    m = W.Wizard(_args(payload=None, maintenance=True), app)
    qtbot.addWidget(m); m.show()
    wel = m.page(W.P_WELCOME)
    assert wel.radios["repair"].isVisible()
    _shot(m, "8_maintenance")
    wel.radios["uninstall"].setChecked(True)
    m.next()
    assert m.currentId() == W.P_UNINSTALL
    m.next()
    un = m.page(W.P_INSTALL)
    qtbot.waitUntil(lambda: un.done, timeout=120_000)
    assert un.ok, un.log.toPlainText()[-800:]
    assert not app.exists() and (root / "Daten" / "Projekte" / "mein Projekt.zvproj").read_bytes() == b"data"
    assert not list((root / "shortcuts").rglob("*.lnk"))
    m.close()
