"""Word alignment between reference script and ASR hypothesis; WER and error classification.

Error ops: substitution, missing (in script, not heard), unexpected (heard, not in script), repeated (an insertion that
repeats the previous heard word or an adjacent script word). WER = (S + D + I) / N_ref, repeated counted as insertions.

Not errors, but reported (Phase 6I-A):
- equal also covers compounds written differently that sound the same ("back up" == "backup", "every day" == "everyday"),
- homophone: words that sound identical, which ASR cannot tell apart ("they're" ~ "their", "there" ~ "their"),
- formatting: a "dollar"/"cent" that only exists because ASR wrote "$1, $3, and $6" for "one, three and six dollars".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

ERROR_KINDS = ("substitution", "missing", "unexpected", "repeated")
NOTE_KINDS = ("homophone", "formatting")
HOMOPHONES = [{"their", "there"}, {"to", "too", "two"}, {"hear", "here"}, {"new", "knew"}, {"by", "buy"},
              {"whole", "hole"}, {"weather", "whether"}, {"principal", "principle"}]
HOMOPHONE_PAIRS = {("they", "are"): {"their", "there"}, ("you", "are"): {"your"}, ("it", "is"): {"its"},
                   ("who", "is"): {"whose"}}


def _homophone(a: str, b: str) -> bool:
    return any(a in g and b in g for g in HOMOPHONES)


@dataclass
class Op:
    kind: str              # equal | substitution | missing | unexpected | repeated | homophone | formatting
    ref: str | None        # normalised script word(s)
    hyp: str | None        # normalised heard word(s)
    ref_idx: int | None    # index in normalised ref token list (first one for 2-word matches)
    hyp_idx: int | None    # index in normalised hyp token list (first one for 2-word matches)
    ref_n: int = 1         # script tokens covered (2 for "back up" == "backup")
    hyp_n: int = 1


@dataclass
class Alignment:
    ops: list[Op] = field(default_factory=list)

    def counts(self) -> dict:
        c = {k: 0 for k in ("equal", *ERROR_KINDS, *NOTE_KINDS)}
        n = 0
        for o in self.ops:
            c[o.kind] += 1
            if o.ref is not None:
                n += o.ref_n
        errs = sum(c[k] for k in ERROR_KINDS)
        c.update(ref_words=n, errors=errs, wer=round(errs / n, 4) if n else (0.0 if errs == 0 else 1.0))
        return c

    def to_dicts(self) -> list[dict]:
        return [asdict(o) for o in self.ops]


def align(ref: list[str], hyp: list[str], soft: list[bool] | None = None) -> Alignment:
    """Levenshtein alignment (unit costs) plus zero-cost 2:1 / 1:2 matches for compounds and homophone pairs.
    soft[j]: hyp token j may be reported as formatting when unmatched and the script has that word elsewhere."""
    n, m = len(ref), len(hyp)
    INF = 10**9
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0

    # costs x2: a soft token (symbol-generated "dollar") is cheaper to insert, so "$1, $3, and $6" vs
    # "one, three and six dollars" aligns as two formatting insertions, not as "and" -> "dollar"
    def sub(i, j):                 # cost of ref[i-1] ~ hyp[j-1]
        r, h = ref[i - 1], hyp[j - 1]
        return 0 if r == h or _homophone(r, h) else 2

    def ins(j):
        return 1 if soft and soft[j - 1] else 2

    def two_one(i, j):             # ref[i-2], ref[i-1] ~ hyp[j-1]
        a, b, h = ref[i - 2], ref[i - 1], hyp[j - 1]
        return a + b == h or h in HOMOPHONE_PAIRS.get((a, b), ())

    def one_two(i, j):             # ref[i-1] ~ hyp[j-2], hyp[j-1]
        r, a, b = ref[i - 1], hyp[j - 2], hyp[j - 1]
        return a + b == r or r in HOMOPHONE_PAIRS.get((a, b), ())

    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            best = INF
            if i and j:
                best = d[i - 1][j - 1] + sub(i, j)
            if i:
                best = min(best, d[i - 1][j] + 2)
            if j:
                best = min(best, d[i][j - 1] + ins(j))
            if i >= 2 and j and two_one(i, j):
                best = min(best, d[i - 2][j - 1])
            if i and j >= 2 and one_two(i, j):
                best = min(best, d[i - 1][j - 2])
            d[i][j] = best
    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i and j and d[i][j] == d[i - 1][j - 1] + sub(i, j):
            r, h = ref[i - 1], hyp[j - 1]
            kind = "equal" if r == h else "homophone" if _homophone(r, h) else "substitution"
            ops.append(Op(kind, r, h, i - 1, j - 1)); i -= 1; j -= 1
        elif i >= 2 and j and two_one(i, j) and d[i][j] == d[i - 2][j - 1]:
            a, b, h = ref[i - 2], ref[i - 1], hyp[j - 1]
            ops.append(Op("equal" if a + b == h else "homophone", f"{a} {b}", h, i - 2, j - 1, ref_n=2))
            i -= 2; j -= 1
        elif i and j >= 2 and one_two(i, j) and d[i][j] == d[i - 1][j - 2]:
            r, a, b = ref[i - 1], hyp[j - 2], hyp[j - 1]
            ops.append(Op("equal" if a + b == r else "homophone", r, f"{a} {b}", i - 1, j - 2, hyp_n=2))
            i -= 1; j -= 2
        elif i and d[i][j] == d[i - 1][j] + 2:
            ops.append(Op("missing", ref[i - 1], None, i - 1, None)); i -= 1
        else:
            ops.append(Op("unexpected", None, hyp[j - 1], None, j - 1)); j -= 1
    ops.reverse()
    refset = set(ref)
    for k, o in enumerate(ops):
        if o.kind != "unexpected":
            continue
        if soft and soft[o.hyp_idx] and o.hyp in refset:
            o.kind = "formatting"
            continue
        prev_hyp = hyp[o.hyp_idx - 1] if o.hyp_idx and o.hyp_idx > 0 else None
        nxt_ref = next((x.ref for x in ops[k + 1:] if x.ref is not None), None)
        prv_ref = next((x.ref for x in reversed(ops[:k]) if x.ref is not None), None)
        if o.hyp in (prev_hyp, nxt_ref, prv_ref):
            o.kind = "repeated"
    return Alignment(ops)
