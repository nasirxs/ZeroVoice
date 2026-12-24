"""Zero Voice themes (UI_DESIGN.md §6). Original palette with teal accents; dark is the default, light is kept."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

THEMES = {
    "dark": {"window": "#14161B", "panel": "#1C2027", "raised": "#252A33", "sunken": "#101317", "text": "#E6E8EB",
             "text2": "#98A2AE", "disabled": "#5C6570", "accent": "#2EC4B6", "accent_hover": "#45D6C9",
             "wave": "#3DD6C8", "wave_edge": "#9BF0E8", "wave_bg": "#111419", "lane": "#1A1E25", "lane_alt": "#171B21",
             "border": "#2C323C", "playhead": "#FFB020", "ok": "#4CC38A", "warn": "#F5A524", "error": "#F2555A",
             "on_accent": "#06201D", "meter_lo": "#2FBF71", "meter_mid": "#E8C547", "meter_hi": "#F2555A",
             "clip_head": "#23464A", "selection": "#2EC4B6"},
    "light": {"window": "#F1F3F6", "panel": "#FFFFFF", "raised": "#E7EBF0", "sunken": "#E2E6EC", "text": "#1B1F24",
              "text2": "#5B6470", "disabled": "#A3ABB5", "accent": "#0F8F85", "accent_hover": "#13A598",
              "wave": "#0F8F85", "wave_edge": "#0A5F58", "wave_bg": "#FAFBFC", "lane": "#F4F6F9", "lane_alt": "#EEF1F5",
              "border": "#CFD5DD", "playhead": "#D98200", "ok": "#1F9D5C", "warn": "#B86E00", "error": "#D32F35",
              "on_accent": "#FFFFFF", "meter_lo": "#1F9D5C", "meter_mid": "#C99A00", "meter_hi": "#D32F35",
              "clip_head": "#CDEBE8", "selection": "#0F8F85"},
}


def colors(name: str) -> dict:
    return THEMES.get(name, THEMES["dark"])


def palette(name: str) -> QPalette:
    c = colors(name)
    p = QPalette()
    for role, key in ((QPalette.Window, "window"), (QPalette.Base, "panel"), (QPalette.AlternateBase, "raised"),
                      (QPalette.Button, "raised"), (QPalette.ToolTipBase, "raised"), (QPalette.WindowText, "text"),
                      (QPalette.Text, "text"), (QPalette.ButtonText, "text"), (QPalette.ToolTipText, "text"),
                      (QPalette.PlaceholderText, "text2"), (QPalette.Highlight, "accent"),
                      (QPalette.HighlightedText, "on_accent"), (QPalette.Link, "accent")):
        p.setColor(role, QColor(c[key]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(c["disabled"]))
    return p


def stylesheet(name: str) -> str:
    c = colors(name)
    return f"""
    QWidget {{ font-family: 'Segoe UI'; font-size: 9.5pt; }}
    QMainWindow::separator {{ background: {c['border']}; width: 3px; height: 3px; }}
    QMainWindow::separator:hover {{ background: {c['accent']}; }}
    QDockWidget {{ color: {c['text']}; }}
    QDockWidget::title {{ background: {c['raised']}; padding: 5px 8px; font-weight: 600;
        border-bottom: 1px solid {c['border']}; }}
    QDockWidget::close-button, QDockWidget::float-button {{ border: 1px solid transparent; border-radius: 3px; padding: 1px; }}
    QDockWidget::close-button:hover, QDockWidget::float-button:hover {{ background: {c['border']}; }}
    QToolBar {{ background: {c['panel']}; border: 0; border-bottom: 1px solid {c['border']}; spacing: 2px; padding: 3px 4px; }}
    QToolBar::separator {{ background: {c['border']}; width: 1px; margin: 4px 6px; }}
    QToolButton {{ padding: 4px; border-radius: 5px; color: {c['text']}; border: 1px solid transparent; }}
    QToolButton:hover {{ background: {c['raised']}; border-color: {c['border']}; }}
    QToolButton:pressed {{ background: {c['sunken']}; }}
    QToolButton:checked {{ background: {c['raised']}; border: 1px solid {c['accent']}; }}
    QToolButton:disabled {{ color: {c['disabled']}; }}
    QToolButton#prod {{ padding: 4px 10px; font-weight: 600; border: 1px solid {c['accent']}; background: {c['raised']}; }}
    QToolButton#prod:hover {{ background: {c['border']}; }}
    QToolButton#quiet {{ padding: 4px 8px; border: 1px solid {c['border']}; background: {c['raised']}; }}
    QToolButton#generate {{ background: {c['accent']}; color: {c['on_accent']}; font-weight: 700; padding: 4px 14px;
        border: 1px solid {c['accent']}; }}
    QToolButton#generate:hover {{ background: {c['accent_hover']}; }}
    QToolButton#prod:disabled, QToolButton#generate:disabled, QToolButton#quiet:disabled {{ background: {c['raised']}; color: {c['disabled']};
        border: 1px dashed {c['border']}; }}
    QLabel#clock {{ font-family: 'Cascadia Mono', 'Consolas'; font-size: 15pt; color: {c['accent']};
        background: {c['sunken']}; border: 1px solid {c['border']}; border-radius: 5px; padding: 0 8px; }}
    QPlainTextEdit#script {{ font-size: 11pt; padding: 6px 8px; line-height: 140%; }}
    QToolButton#collapse {{ padding: 2px 8px; border: 1px solid {c['border']}; background: {c['raised']}; }}
    QMenuBar {{ background: {c['panel']}; }}
    QMenuBar::item {{ padding: 4px 9px; }}
    QMenuBar::item:selected, QMenu::item:selected {{ background: {c['accent']}; color: {c['on_accent']}; }}
    QMenu {{ background: {c['panel']}; border: 1px solid {c['border']}; padding: 4px; }}
    QMenu::item {{ padding: 5px 24px 5px 24px; border-radius: 3px; }}
    QMenu::item:disabled {{ color: {c['disabled']}; }}
    QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 8px; }}
    QStatusBar {{ background: {c['panel']}; border-top: 1px solid {c['border']}; color: {c['text2']}; }}
    QStatusBar QLabel {{ padding: 0 6px; }}
    QTabWidget::pane {{ border: 1px solid {c['border']}; top: -1px; }}
    QTabBar::tab {{ background: {c['raised']}; padding: 6px 14px; border: 1px solid {c['border']}; border-bottom: 0;
        color: {c['text2']}; }}
    QTabBar::tab:selected {{ background: {c['panel']}; color: {c['accent']}; border-top: 2px solid {c['accent']}; }}
    QTabBar::tab:hover {{ color: {c['text']}; }}
    QPlainTextEdit, QTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget, QListWidget {{
        background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 3px;
        selection-background-color: {c['accent']}; selection-color: {c['on_accent']}; }}
    QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {c['accent']}; }}
    QPushButton {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 5px 12px; }}
    QPushButton:hover {{ border-color: {c['accent']}; }}
    QPushButton#primary {{ background: {c['accent']}; color: {c['on_accent']}; border: 0; font-weight: 700; padding: 7px 12px; }}
    QPushButton#primary:hover {{ background: {c['accent_hover']}; }}
    QPushButton:disabled {{ color: {c['disabled']}; }}
    QPushButton#primary:disabled {{ background: {c['raised']}; color: {c['disabled']}; border: 1px dashed {c['border']}; }}
    QGroupBox {{ border: 1px solid {c['border']}; border-radius: 5px; margin-top: 14px; padding-top: 6px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {c['accent']}; font-weight: 600; }}
    QSlider::groove:horizontal {{ height: 4px; background: {c['sunken']}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {c['accent']}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ width: 12px; margin: -5px 0; border-radius: 6px; background: {c['text']}; }}
    QSlider::handle:horizontal:hover {{ background: {c['accent_hover']}; }}
    QProgressBar {{ background: {c['sunken']}; border: 1px solid {c['border']}; border-radius: 4px; text-align: center;
        height: 16px; color: {c['text']}; }}
    QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
    QScrollBar:horizontal {{ height: 12px; background: {c['window']}; }}
    QScrollBar:vertical {{ width: 12px; background: {c['window']}; }}
    QScrollBar::handle {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 5px; min-width: 24px;
        min-height: 24px; }}
    QScrollBar::handle:hover {{ background: {c['border']}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QToolTip {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 4px; }}
    QLabel#muted {{ color: {c['text2']}; }}
    QLabel#section {{ color: {c['text2']}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }}
    QLabel#badge_ok {{ color: {c['ok']}; }}
    QLabel#badge_warn {{ color: {c['warn']}; }}
    QLabel#badge_error {{ color: {c['error']}; }}
    QHeaderView::section {{ background: {c['raised']}; padding: 4px; border: 0; border-right: 1px solid {c['border']}; }}
    QCheckBox::indicator:checked {{ background: {c['accent']}; border: 1px solid {c['accent']}; border-radius: 3px; }}
    QCheckBox::indicator:unchecked {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 3px; }}
    QCheckBox::indicator {{ width: 13px; height: 13px; }}
    QGroupBox#fold::indicator {{ width: 0px; height: 0px; border: none; background: transparent; image: none; }}
    QGroupBox#fold::title {{ color: {c['accent']}; }}
    QToolButton#favheader {{ border: 0; background: transparent; padding: 2px 0; color: {c['text2']}; font-size: 8pt;
        font-weight: 700; letter-spacing: 1px; }}
    QToolButton#favheader:hover {{ color: {c['text']}; background: transparent; border: 0; }}
    QToolButton#favslot {{ min-height: 22px; padding: 1px 0; border-radius: 11px; font-weight: 600;
        border: 1px dashed {c['border']}; background: transparent; color: {c['disabled']}; }}
    QToolButton#favslot[filled="true"] {{ border: 1px solid {c['border']}; background: {c['raised']}; color: {c['text']}; }}
    QToolButton#favslot:hover {{ border: 1px solid {c['accent']}; color: {c['text']}; }}
    QToolButton#favslot:checked {{ border: 1px solid {c['accent']}; background: {c['accent']}; color: {c['on_accent']}; }}
    QToolButton#favsig {{ padding: 2px 7px; border-radius: 11px; font-weight: 600; border: 1px solid {c['accent']};
        background: {c['raised']}; color: {c['text']}; }}
    QToolButton#favsig:hover {{ background: {c['border']}; }}
    QToolButton#favsig:checked {{ background: {c['accent']}; color: {c['on_accent']}; }}
    QFrame#profile_status {{ background: {c['sunken']}; border: 1px solid {c['border']}; border-radius: 4px; }}
    QLabel#profile_dirty {{ color: {c['warn']}; font-weight: 600; }}
    QLabel#profile_saved {{ color: {c['text2']}; }}
    QToolButton#profaction {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 4px 3px; }}
    QToolButton#profaction:hover {{ border-color: {c['accent']}; }}
    QToolButton#profaction:pressed {{ background: {c['sunken']}; }}
    QToolButton#profaction:disabled {{ color: {c['disabled']}; border-color: {c['border']}; }}
    QToolButton#profaction::menu-indicator {{ image: none; width: 0; }}
    """


def apply(app, name: str):
    app.setStyle("Fusion")
    app.setPalette(palette(name))
    app.setStyleSheet(stylesheet(name))
