"""Theme-coloured SVG icons (assets/icons, original to Zero Voice) and the replaceable branding (assets/branding)."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

ASSETS = Path(__file__).resolve().parent / "assets"
ICONS = ASSETS / "icons"
BRANDING = ASSETS / "branding"
SIZES = (16, 20, 24, 32, 48, 64)          # enough for 100–300 % Windows display scaling


@lru_cache(maxsize=512)
def _pixmap(name: str, color: str, size: int) -> QPixmap:
    svg = (ICONS / f"{name}.svg").read_text(encoding="utf-8").replace("currentColor", color)
    r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF(0, 0, size, size))
    p.end()
    return pm


def icon(name: str, theme_name: str, color_key: str = "text") -> QIcon:
    c = theme.colors(theme_name)
    ic = QIcon()
    if not (ICONS / f"{name}.svg").is_file():
        return ic
    for s in SIZES:
        ic.addPixmap(_pixmap(name, c[color_key], s), QIcon.Normal)
        ic.addPixmap(_pixmap(name, c["disabled"], s), QIcon.Disabled)
    return ic


# Official Zero Voice branding (Phase 6G, owner-approved). Used as supplied: never redrawn, recoloured or re-encoded.
LOGO_PNG = BRANDING / "ZeroVoice-logo.png"      # 1024 px, transparent: About box, large icon sizes
APP_ICO = BRANDING / "ZeroVoice.ico"            # 16-256 px: window, taskbar, shortcut; future exe/installer icon
APP_USER_MODEL_ID = "ZeroVoice.ZeroVoice.App"   # Windows taskbar identity (own button + icon, not python's)


def logo_path() -> Path | None:
    """The official logo PNG; older slot names, then the original placeholder, only if it is missing."""
    for p in (LOGO_PNG, BRANDING / "logo.svg", BRANDING / "logo.png"):
        if p.is_file():
            return p
    p = ASSETS / "zerovoice.svg"
    return p if p.is_file() else None


def ico_path() -> Path | None:
    for p in (APP_ICO, BRANDING / "app.ico", ASSETS / "zerovoice.ico"):
        if p.is_file():
            return p
    return None


def app_icon() -> QIcon:
    """Window/taskbar icon: the ICO's hand-made sizes (16-256 px) for exact rendering at every Windows display
    scale, plus the 1024 px PNG for anything larger."""
    ic = QIcon()
    if (p := ico_path()):
        ic = QIcon(str(p))
    if (p := logo_path()) and p.suffix == ".png":
        ic.addFile(str(p))
    elif not ic.availableSizes() and p:
        ic = QIcon(str(p))
    return ic


def logo_pixmap(size: int, dpr: float = 1.0) -> QPixmap:
    """The logo at `size` logical px for a screen with device-pixel ratio `dpr` (smooth scaling only; alpha kept)."""
    p = logo_path()
    if not p:
        return QPixmap()
    px = max(1, round(size * dpr))
    pm = QPixmap(str(p)).scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pm.setDevicePixelRatio(dpr)
    return pm


def set_taskbar_identity():
    """Windows: give the process its own AppUserModelID so the taskbar shows the Zero Voice icon (pythonw.exe would
    otherwise group it under Python). No effect elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:          # never stop the app over an icon
        pass
