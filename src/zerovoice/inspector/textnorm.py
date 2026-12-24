"""English text normalisation applied identically to script and transcript before alignment.

Removes formatting differences (case, punctuation, contractions, digits, US/UK spelling) so that only
word-level differences count. Each returned token keeps the index of the source word it came from.
"""
from __future__ import annotations

import re

CONTRACTIONS = {
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would", "you're": "you are", "you've": "you have",
    "you'll": "you will", "you'd": "you would", "we're": "we are", "we've": "we have", "we'll": "we will",
    "we'd": "we would", "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "he's": "he is", "she's": "she is", "it's": "it is", "that's": "that is", "there's": "there is",
    "what's": "what is", "who's": "who is", "here's": "here is", "let's": "let us", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not", "don't": "do not", "doesn't": "does not",
    "didn't": "did not", "can't": "can not", "cannot": "can not", "won't": "will not", "wouldn't": "would not",
    "shouldn't": "should not", "couldn't": "could not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "gonna": "going to", "wanna": "want to", "ok": "okay",
}
UK_US = {"colour": "color", "favourite": "favorite", "organise": "organize", "realise": "realize", "centre": "center",
         "behaviour": "behavior", "honour": "honor", "labour": "labor", "theatre": "theater", "analyse": "analyze",
         "programme": "program", "travelling": "traveling", "recognise": "recognize", "apologise": "apologize"}
UNITS = {"tb": "terabytes", "gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes"}
SYMBOLS = {"%": " percent ", "&": " and ", "+": " plus ", "@": " at "}
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= div:
            rest = n % div
            return number_words(n // div) + " " + name + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def _expand_number(tok: str) -> str:
    t = tok.replace(",", "")
    if re.fullmatch(r"\d+", t):
        n = int(t)
        if len(t) == 4 and 1100 <= n <= 2099 and n % 100 != 0 and not (2000 <= n <= 2009):  # years: 1999, 2026
            return number_words(n // 100) + " " + (("oh " + _ONES[n % 100]) if n % 100 < 10 else number_words(n % 100))
        return number_words(n)
    if re.fullmatch(r"\d+\.\d+", t):
        a, b = t.split(".")
        return number_words(int(a)) + " point " + " ".join(_ONES[int(c)] for c in b)
    m = re.fullmatch(r"(\d+)(st|nd|rd|th)", t)
    if m:  # rare in scripts; keep a stable spelled form
        return number_words(int(m.group(1))) + " " + m.group(2)
    return tok


def normalize(text: str) -> list[tuple[str, int]]:
    """Return [(normalised_token, source_word_index)], source words = text.split()."""
    out: list[tuple[str, int]] = []
    for i, raw in enumerate(text.split()):
        w = raw.lower().replace("’", "'").replace("‘", "'").replace("—", " ").replace("–", " ")
        for s, rep in SYMBOLS.items():
            w = w.replace(s, rep)
        w = re.sub(r"\$(\d[\d,]*)\.(\d\d)(?!\d)", r"\1 dollars \2 cents", w)   # $6.95 = six dollars (and) 95 cents
        w = re.sub(r"\$(\d[\d,.]*)", r"\1 dollars", w)
        w = re.sub(r"[-/]", " ", w)
        w = re.sub(r"[^\w' .,]", "", w)
        for part in w.split():
            part = part.strip(".,'")
            if not part:
                continue
            part = re.sub(r"(?<=\d),(?=\d{3})", "", part)
            m_unit = re.fullmatch(r"(\d[\d,.]*)(tb|gb|mb|kb)", part)
            if m_unit:                                   # 42TB = forty two terabytes
                part = f"{m_unit.group(1)} {UNITS[m_unit.group(2)]}"
            elif re.fullmatch(r"[a-z]+\d+|\d+[a-z]+", part) and not re.fullmatch(r"\d+(st|nd|rd|th)", part):
                part = " ".join(re.findall(r"[a-z]+|\d+", part))      # B2 = b two, 4K = four k
            if re.search(r"\d", part):
                part = " ".join(_expand_number(x) if re.search(r"\d", x) else x for x in part.split())
            part = part.replace(",", " ").replace(".", " ")
            for tok in part.split():
                tok = tok.strip("'")
                tok = CONTRACTIONS.get(tok, tok)
                for sub in tok.split():
                    sub = UK_US.get(sub, sub)
                    if sub.endswith("'s") and len(sub) > 2:  # possessive: keep base + s marker consistently
                        sub = sub[:-2] + "s"
                    if sub:
                        out.append((sub, i))
    return out


# ---------- Phase 6I-A: number / money phrasing equivalence (applied identically to script and transcript) ----------
SCALES = {"hundred", "thousand", "million", "billion"}
NUMBER_WORDS = set(_ONES) | set(_TENS[2:]) | SCALES
PLURALS = {"dollars": "dollar", "cents": "cent"}


def _cents_follow(tok: list[str], k: int) -> bool:
    """tok[k:] is a number followed by "cent": the "and" before it is the money "and" ("six dollars and 95 cents")."""
    while k < len(tok) and tok[k] in NUMBER_WORDS:
        k += 1
    return k < len(tok) and tok[k] == "cent"


def canonical(items: list) -> list:
    """Number phrasing that sounds the same but is written differently, made equal on BOTH sides:
    - "seven hundred and forty" == "740" (and after hundred/thousand/... before a number word),
    - "six dollars and ninety-five cents" == "$6.95" (and between dollar(s) and a number of cents),
    - "a hundred" / "a thousand" / "a dollar" == "one hundred" / "1,000" / "$1",
    - dollar(s) / cent(s): singular == plural ("a ten-dollar fee" == "$10 fee").
    Only these number contexts change: a standalone "and" (e.g. "And then") is always compared."""
    tok = [PLURALS.get(x[0], x[0]) for x in items]
    out = []
    for i, x in enumerate(items):
        t = tok[i]
        prv = tok[i - 1] if i else None
        nxt = tok[i + 1] if i + 1 < len(tok) else None
        if t == "and" and nxt in NUMBER_WORDS and (prv in SCALES or (prv == "dollar" and _cents_follow(tok, i + 1))):
            continue
        if t == "a" and nxt in SCALES | {"dollar"}:
            t = "one"
        out.append((t, *x[1:]))
    return out


_CONT = re.compile(r"^[.,]\d|^%$")


def merge_asr_words(words: list[dict]) -> list[dict]:
    """Whisper splits one spoken number into word pieces ("1" ",000", "$6" ".95", "2" ".4", "99" "%"):
    join a piece to the preceding number so it is normalised as one number."""
    out: list[dict] = []
    for w in words:
        txt = w["word"].strip()
        if out and _CONT.match(txt) and re.search(r"\d$", out[-1]["word"].strip()):
            m = dict(out[-1])
            m["word"] = m["word"].rstrip() + txt
            m["end"] = w.get("end", m.get("end"))
            m["probability"] = min(m.get("probability", 1.0), w.get("probability", 1.0))
            out[-1] = m
        else:
            out.append(w)
    return out
