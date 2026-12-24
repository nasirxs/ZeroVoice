"""Beginner mode step bar: 1 Voice → 2 Script → 3 Generate → 4 Review → 5 Master → 6 Export (UI_DESIGN.md §3).
Shows which steps are done, highlights the next one with one sentence of help; clicking a step goes to its controls.
Switching modes never changes the project."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QWidget

STEPS = ("Voice", "Script", "Generate", "Review", "Master", "Export")
HELP = ("Choose your voice (only voices with a consent record can be used).",
        "Type or paste your script in the Script box.",
        "Press ⚡ Generate: sentences appear on the timeline as they are spoken.",
        "Inspect All checks every sentence; use “Fix flagged sentences” for any problems.",
        "Master the timeline: the style's preset sets loudness and polish.",
        "Export the master (WAV or MP3).",
        "All done — your audio is exported. Edit the script or try another style any time.")


class StepBar(QWidget):
    step_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        h = QHBoxLayout(self); h.setContentsMargins(6, 0, 6, 0); h.setSpacing(2)
        self.buttons = []
        for i, name in enumerate(STEPS):
            if i:
                arrow = QLabel("→"); arrow.setObjectName("muted"); h.addWidget(arrow)
            b = QToolButton(); b.setText(f"{i + 1} {name}"); b.setAutoRaise(True)
            b.clicked.connect(lambda _=False, k=i: self.step_clicked.emit(k))
            h.addWidget(b); self.buttons.append(b)
        self.hint = QLabel(); self.hint.setObjectName("muted")
        h.addSpacing(10); h.addWidget(self.hint)
        self.done: list[bool] = [False] * len(STEPS)
        self.current = 0
        self.set_state(self.done)

    def set_state(self, done: list[bool]):
        """done[i]: step i complete. The current step is the first one not done."""
        self.done = list(done)
        self.current = next((i for i, d in enumerate(done) if not d), len(STEPS))
        for i, b in enumerate(self.buttons):
            mark = "✔ " if done[i] else ""
            b.setText(f"{mark}{i + 1} {STEPS[i]}")
            f = b.font(); f.setBold(i == self.current); b.setFont(f)
            b.setToolTip(HELP[i])
        self.hint.setText(HELP[self.current])
