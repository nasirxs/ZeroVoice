"""Phase 6G: official Zero Voice branding — files kept exactly as approved, used for window/taskbar/shortcut/About,
crisp at Windows display scaling, transparent on dark and light themes."""
import ctypes
import hashlib
import struct
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage

from zerovoice.app import icons

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "cache" / "tmp" / "shots"
APPROVED = {"ZeroVoice-logo.png": "57c6265561babd34cfa810b0aac6f1adba0ea0dc7d5f09e4d61754aca176ad62",
            "ZeroVoice.ico": "517516ef13ea4d1b048741a66e9d638f66c83af228c0cee75652f84569a7c329"}
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def test_approved_files_unchanged_and_used():
    for name, h in APPROVED.items():
        assert hashlib.sha256((icons.BRANDING / name).read_bytes()).hexdigest() == h, name
    assert icons.logo_path() == icons.LOGO_PNG and icons.ico_path() == icons.APP_ICO
    b = icons.APP_ICO.read_bytes()
    n = struct.unpack("<HHH", b[:6])[2]
    sizes = sorted((b[6 + 16 * i] or 256) for i in range(n))
    assert tuple(sizes) == ICO_SIZES                                         # 16-256 px for exe/installer later


def test_app_icon_uses_exact_ico_frames_and_keeps_transparency(qapp):
    ic = icons.app_icon()
    avail = {s.width() for s in ic.availableSizes()}
    assert set(ICO_SIZES) <= avail and 1024 in avail
    ico = QImage(str(icons.APP_ICO))                                         # Qt reads the largest frame first
    for s in (16, 32, 48):                                                   # small sizes: the hand-made ICO frame
        got = ic.pixmap(QSize(s, s)).toImage().convertToFormat(QImage.Format_ARGB32)
        assert got.size() == QSize(s, s) and got.hasAlphaChannel()
        assert got.pixelColor(0, 0).alpha() == 0                             # transparent corner kept
    assert not ico.isNull()


@pytest.mark.parametrize("dpr", (1.0, 1.25, 1.5, 2.0))
def test_logo_pixmap_scales_for_windows_display_scaling(qapp, dpr):
    pm = icons.logo_pixmap(96, dpr)
    assert pm.width() == round(96 * dpr) and abs(pm.deviceIndependentSize().width() - 96) < 0.5
    im = pm.toImage()
    assert im.hasAlphaChannel() and im.pixelColor(0, 0).alpha() == 0
    src = QImage(str(icons.LOGO_PNG))
    # same colours: the centre pixel of the scaled logo matches the original's (no recolouring or effects)
    c1, c2 = im.pixelColor(im.width() // 2, im.height() // 2), src.pixelColor(src.width() // 2, src.height() // 2)
    assert max(abs(c1.red() - c2.red()), abs(c1.green() - c2.green()), abs(c1.blue() - c2.blue())) <= 12


def test_taskbar_identity_set_before_window():
    if sys.platform != "win32":
        pytest.skip("Windows only")
    icons.set_taskbar_identity()
    out = ctypes.c_wchar_p()
    assert ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(out)) == 0
    assert out.value == icons.APP_USER_MODEL_ID
    main = (ROOT / "src" / "zerovoice" / "app" / "main.py").read_text(encoding="utf-8")
    assert main.index("set_taskbar_identity()") < main.index("QApplication([")


def test_shortcuts_use_official_icon():
    assert r"assets\branding\ZeroVoice.ico" in (ROOT / "scripts" / "make_shortcut.ps1").read_text(encoding="utf-8-sig")
    lnk = ROOT / "Zero Voice.lnk"
    if not lnk.exists():
        pytest.skip("shortcut not created on this machine")
    import subprocess
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}').IconLocation"],
                       capture_output=True, text=True)
    assert r.stdout.strip().lower() == f"{icons.APP_ICO},0".lower()


@pytest.mark.parametrize("theme_name", ("dark", "light"))
def test_about_box_shows_logo_on_both_themes(qtbot, theme_name, tmp_path):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    from PySide6.QtWidgets import QApplication
    w = MainWindow(AppSettings(tmp_path / "s.ini")); qtbot.addWidget(w)
    w.set_theme(theme_name)
    bg = QApplication.instance().palette().window().color().lightness()
    assert (bg > 128) == (theme_name == "light")                           # the theme really changed
    w.show_about()
    box = w._about
    qtbot.waitUntil(lambda: bool(box.isVisible()))
    pm = box.iconPixmap()
    assert not pm.isNull() and abs(pm.deviceIndependentSize().width() - 96) < 0.5
    assert "Zero Voice" in box.text() and "nothing is uploaded" in box.text()
    SHOTS.mkdir(parents=True, exist_ok=True)
    box.grab().save(str(SHOTS / f"about_{theme_name}.png"))
    box.close(); w.close()
