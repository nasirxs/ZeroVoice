"""Pure-Python text utilities shared by engines and the inspector (no torch imports)."""
from __future__ import annotations

import re

_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "st", "sr", "jr", "mt", "vs", "etc", "e.g", "i.e",
                  "fig", "approx", "dept", "inc", "ltd", "co", "u.s", "u.k"}


def split_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation while keeping it. Paragraph breaks are also boundaries.

    Common title/abbreviation periods (Dr., Mr., e.g., U.K.) do not end a sentence.
    """
    parts: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = " ".join(para.split())
        merged: list[str] = []
        for s in re.split(r"(?<=[.!?…])\s+(?=[\"'“‘(\[]?[A-Z0-9])", para):
            s = s.strip()
            if not s:
                continue
            last_word = merged[-1].rsplit(" ", 1)[-1].lower().rstrip(".") if merged else ""
            if merged and merged[-1].endswith(".") and last_word in _ABBREVIATIONS:
                merged[-1] = f"{merged[-1]} {s}"
            else:
                merged.append(s)
        parts += merged
    return parts


def paragraph_ends(script: str) -> list[int]:
    """Indices of the sentence units (as made by split_sentences) that end a paragraph (blank line), last excluded."""
    ends, n = [], 0
    for para in re.split(r"\n\s*\n", script.strip()):
        k = len(split_sentences(para))
        if k:
            n += k
            ends.append(n - 1)
    return ends[:-1]


# Punctuation-based delivery guidance (advice only: the script is never changed automatically). The voice model
# responds to punctuation: commas and full stops become phrase breaks, "?" lifts the ending, "!" adds energy,
# an ellipsis or dash holds a pause. Verified in Phase 3C (v4_paced_shaped = punctuation-only phrasing).
_JOINED = re.compile(r"\b([a-z]{3,})([A-Z][a-z]{2,})\b")          # everydaFirst (not YouTube, iPhone, macOS)
_BROKEN = re.compile(r"[.!?]\s+([a-z]\w*(?:\s+\w+){0,2})")                    # "mechanism. y life": text cut and pasted
_LETTER = re.compile(r"(?<![\w'’.-])([b-hj-zB-HJ-Z])(?![\w'’.-])")   # lone letter other than a / I


def script_problems(text: str) -> list[dict]:
    """Likely damaged script text (e.g. two passages pasted into each other). Read only: the script is never changed.
    Regenerating cannot fix these; the text must be edited."""
    out = []
    for m in _JOINED.finditer(text):
        out.append({"kind": "joined", "token": m.group(0),
                    "text": f'"{m.group(0)}" looks like two words joined ("{m.group(1)}" + "{m.group(2)}").'})
    for m in _BROKEN.finditer(text):
        out.append({"kind": "broken", "token": m.group(1),
                    "text": f'"{m.group(0).strip()}…": a sentence starts in lower case — text may be cut or pasted '
                            "in the wrong place."})
    for m in _LETTER.finditer(text):
        out.append({"kind": "letter", "token": m.group(1),
                    "text": f'A lone letter "{m.group(1)}" — probably part of a broken word.'})
    seen, uniq = set(), []
    for x in out:                                   # one message per token
        if x["token"] not in seen:
            seen.add(x["token"]); uniq.append(x)
    return uniq


def delivery_hints(script: str) -> list[dict]:
    hints = []
    for i, s in enumerate(split_sentences(script)):
        for pr in script_problems(s):
            hints.append({"unit": i, "kind": "script", "text": "Script check: " + pr["text"] + " Regenerating "
                          "cannot fix the script; edit the text."})
    for i, s in enumerate(split_sentences(script)):
        words = s.split()
        commas = s.count(",") + s.count(";") + s.count(":")
        if len(words) > 22 and commas == 0:
            hints.append({"unit": i, "kind": "breath", "text": f"{len(words)} words without a comma — add commas "
                          "where you would breathe for clearer phrasing."})
        elif len(words) > 35:
            hints.append({"unit": i, "kind": "long", "text": f"{len(words)} words — consider splitting into two "
                          "sentences for a more relaxed pace."})
        if s.count("!") > 1 or "!!" in s:
            hints.append({"unit": i, "kind": "energy", "text": "Several exclamation marks — one is enough; more can "
                          "sound shouty or unstable."})
        if re.search(r"[A-Z]{4,}", s) and not re.fullmatch(r"[A-Z0-9 .,!?'-]+", s):
            hints.append({"unit": i, "kind": "caps", "text": "ALL-CAPS words may be spelled out letter by letter; "
                          "use normal case (emphasis comes from punctuation and word order)."})
        if not re.search(r"[.!?…\"')\]]$", s):
            hints.append({"unit": i, "kind": "end", "text": "No closing punctuation — end with . ! or ? so the "
                          "sentence lands naturally."})
    return hints
