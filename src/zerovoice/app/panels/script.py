"""Script editor with per-sentence status colours (generated / approved / all rejected / edited after generation)."""
from __future__ import annotations

import re

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QColor, QSyntaxHighlighter, QTextCharFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit

from ...text import split_sentences
from .. import theme
from .takes import unit_status


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, normalised sentence) in document coordinates. A sentence may span line breaks."""
    out, pos = [], 0
    for sent in split_sentences(text):
        words = sent.split()
        if not words:
            continue
        m = re.compile(r"\s+".join(map(re.escape, words))).search(text, pos)
        if m is None:
            continue
        out.append((m.start(), m.end(), norm(sent)))
        pos = m.end()
    return out


class SentenceHighlighter(QSyntaxHighlighter):
    def __init__(self, doc, theme_name):
        super().__init__(doc)
        self.theme_name = theme_name
        self.status: dict[str, str] = {}       # normalised sentence -> status
        self.active = False                    # a generation project exists
        self._spans: list[tuple[int, int, str]] = []
        self._spans_for: str | None = None
        self._last: str | None = None
        self._timer = QTimer(self, singleShot=True, interval=250, timeout=self._refresh)
        doc.contentsChanged.connect(self._timer.start)   # a wrapped sentence's other lines need re-colouring

    def _refresh(self):
        text = self.document().toPlainText()
        if text != self._last:         # format-only changes also signal contentsChanged: don't loop
            self._last = text
            self.rehighlight()

    def set_info(self, info: dict | None):
        self.status, self.active = {}, bool(info and info.get("units"))
        if self.active:
            if info.get("unit") == "clip":    # single pass: every sentence shares the clip's status
                u = info["units"][0]
                for s in split_sentences(u["text"]):
                    self.status[norm(s)] = unit_status(u)
            else:
                for u in info["units"]:
                    self.status[norm(u["text"])] = unit_status(u)
        self._last = self.document().toPlainText()
        self.rehighlight()

    def spans(self):
        text = self.document().toPlainText()
        if text != self._spans_for:
            self._spans, self._spans_for = sentence_spans(text), text
        return self._spans

    def highlightBlock(self, text: str):
        if not self.active or not text.strip():
            return
        c = theme.colors(self.theme_name())
        colours = {"generated": c["accent"], "approved": c["ok"], "rejected": c["warn"], "pending": c["text2"]}
        b0 = self.currentBlock().position(); b1 = b0 + len(text)
        for start, end, sent in self.spans():
            if end <= b0 or start >= b1:
                continue
            st = self.status.get(sent)
            f = QTextCharFormat()
            if st is None:                           # not in the generated project: new or edited text
                f.setUnderlineStyle(QTextCharFormat.WaveUnderline)
                f.setUnderlineColor(QColor(c["warn"]))
                f.setToolTip("Edited after generation (or new) — generate a new take to use it")
            else:
                bg = QColor(colours[st]); bg.setAlpha(45)
                f.setBackground(bg)
                f.setToolTip(st)
            i = max(start, b0)
            self.setFormat(i - b0, min(end, b1) - i, f)


def _word_at(text: str, i: int) -> str:
    a = b = i
    while a > 0 and text[a - 1].isalnum():
        a -= 1
    while b < len(text) and text[b].isalnum():
        b += 1
    return text[a:b]


ACTIVE_BG, ACTIVE_FG = "#2DD4BF", "#101820"   # active (playing / located) sentence: ~9.6:1 contrast (WCAG AAA)
# normal text selection in the script uses a neutral slate instead of the teal accent, so the two never look alike
SELECTION_CSS = "QPlainTextEdit { selection-background-color: #5A6B80; selection-color: #FFFFFF; }"


class ScriptEdit(QPlainTextEdit):
    sentence_activated = Signal(str)      # double-click a sentence: jump to its clip
    paste_joined = Signal(str)            # a paste landed inside a word: the joined word(s), for a warning
    sentence_clicked = Signal(str)        # single click (no selection made): locate its clip on the timeline
    current: str | None = None            # normalised sentence highlighted for the timeline position

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setStyleSheet(SELECTION_CSS)

    def show_sentence(self, sentence: str | None, scroll: bool = True) -> bool:
        """Highlight one sentence (playback / clicked clip) without touching the text, the cursor or the undo stack;
        scroll it into view when it is off screen. Returns whether it was found."""
        self.current = sentence
        span = next(((a, b) for a, b, s in sentence_spans(self.toPlainText()) if s == sentence), None) \
            if sentence else None
        if span is None:
            self.setExtraSelections([])
            return False
        sel = QTextEdit.ExtraSelection()
        c = QTextCursor(self.document()); c.setPosition(span[0]); c.setPosition(span[1], QTextCursor.KeepAnchor)
        sel.cursor = c
        sel.format.setBackground(QColor(ACTIVE_BG))        # solid Signature Teal, same in both themes
        sel.format.setForeground(QColor(ACTIVE_FG))
        sel.format.setProperty(QTextFormat.FullWidthSelection, False)
        self.setExtraSelections([sel])
        if scroll:
            r, vp = self.cursorRect(QTextCursor(c.block())), self.viewport().rect()
            if r.top() < 0 or r.bottom() > vp.height():
                bar = self.verticalScrollBar()
                line = max(1, self.fontMetrics().lineSpacing())
                bar.setValue(bar.value() + int((r.top() - vp.height() / 3) / line))
        return True

    def mousePressEvent(self, e):
        self._press = e.position().toPoint()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        p0 = getattr(self, "_press", None)
        if p0 is None or self.textCursor().hasSelection() or (e.position().toPoint() - p0).manhattanLength() > 3:
            return
        pos = self.cursorForPosition(e.position().toPoint()).position()
        for start, end, sent in sentence_spans(self.toPlainText()):
            if start <= pos <= end:
                self.sentence_clicked.emit(sent)
                return

    def insertFromMimeData(self, source):
        """Paste exactly as Qt does (plain text, nothing changed); afterwards warn when the pasted text was glued to a
        word on either side — e.g. a cursor inside "everyday" gives "everydaFirst … path. y life"."""
        c = self.textCursor()
        before_txt = self.toPlainText()
        a, b = c.selectionStart(), c.selectionEnd()
        pasted = source.text() if source.hasText() else ""
        left = a > 0 and before_txt[a - 1].isalnum() and pasted[:1].isalnum()
        right = b < len(before_txt) and before_txt[b].isalnum() and pasted[-1:].isalnum()
        super().insertFromMimeData(source)
        if pasted and (left or right):
            after = self.toPlainText()
            joined = [w for w in ((_word_at(after, a) if left else ""),
                                  (_word_at(after, a + len(pasted)) if right else "")) if w]
            self.paste_joined.emit(", ".join(f'"{w}"' for w in joined))

    def mouseDoubleClickEvent(self, e):
        super().mouseDoubleClickEvent(e)
        pos = self.cursorForPosition(e.position().toPoint()).position()
        for start, end, sent in sentence_spans(self.toPlainText()):
            if start <= pos <= end:
                self.sentence_activated.emit(sent)
                return
