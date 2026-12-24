"""Inspector logic tests (no models, no GPU). Run in either env: <env>\\Scripts\\python.exe -I tests\\test_inspector.py"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.inspector.align import align  # noqa: E402
from zerovoice.inspector.report import inspect, to_markdown  # noqa: E402
from zerovoice.inspector.takes import TakeStore  # noqa: E402
from zerovoice.inspector.textnorm import normalize  # noqa: E402
from zerovoice.presets import PRESETS_FILE, assemble, get_preset, load_style_presets, sentence_seed, unit_of  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


def toks(s):
    return [t for t, _ in normalize(s)]


# ---- normalisation ----
check("case/punct", toks("Well, today!") == ["well", "today"])
check("contractions both sides", toks("Let's go, we're here") == toks("let us go we are here"))
check("curly apostrophe", toks("Let’s") == ["let", "us"])
check("numbers", toks("3 apples, 25 pears") == ["three", "apples", "twenty", "five", "pears"])
check("year", toks("in 1999") == ["in", "nineteen", "ninety", "nine"], str(toks("in 1999")))
check("decimal/percent", toks("2.5%") == ["two", "point", "five", "percent"], str(toks("2.5%")))
check("UK/US spelling", toks("colour") == toks("color"))
check("hyphen", toks("well-known") == ["well", "known"])
check("source index kept", [i for _, i in normalize("Hi, we're ok")] == [0, 1, 1, 2])

# ---- alignment ----
a = align(toks("one small change"), toks("one small change")).counts()
check("perfect WER 0", a["wer"] == 0 and a["errors"] == 0)
c = align(toks("one small change could"), toks("one change could")).counts()
check("missing", c["missing"] == 1 and c["wer"] == 0.25, str(c))
c = align(toks("your life is"), toks("your light is")).counts()
check("substitution", c["substitution"] == 1, str(c))
al = align(toks("talk about this"), toks("talk about about this"))
check("repeated", al.counts()["repeated"] == 1 and al.counts()["unexpected"] == 0, str(al.counts()))
c = align(toks("talk about this"), toks("talk um about this")).counts()
check("unexpected", c["unexpected"] == 1 and c["repeated"] == 0, str(c))
c = align([], []).counts()
check("empty", c["wer"] == 0.0)

# ---- report with synthetic timestamped transcript ----
script = (ROOT / "benchmarks" / "scripts" / "07_hook.txt").read_text(encoding="utf-8").strip()
heard = ("What if I told you that one change could make your light so much better? Sounds interesting, right? "
         "Well, today today we are going to talk about um something that might surprise you. Let's get started.").split()
words, tm = [], 0.0
for w in heard:
    words.append({"word": " " + w, "start": round(tm, 2), "end": round(tm + 0.3, 2), "probability": 0.4 if w == "um" else 0.95})
    tm += 0.35
rep = inspect(script, {"words": words, "model": "synthetic"})
s = rep["sentences"]
check("sentences", len(s) == 4)
kinds0 = sorted(e["kind"] for e in s[0]["errors"])
check("s1 missing+substitution", kinds0 == ["missing", "substitution"], str(s[0]["errors"]))
kinds2 = sorted(e["kind"] for e in s[2]["errors"])
check("s3 repeated+unexpected", kinds2 == ["repeated", "unexpected"], str(s[2]["errors"]))
check("clean sentences ok", s[1]["status"] == "ok" and s[3]["status"] == "ok")
check("flagged list", rep["sentences_flagged"] == [0, 2])
check("timestamps monotonic", all(x["start"] <= x["end"] for x in s) and s[1]["start"] >= s[0]["end"])
sub = [e for e in s[0]["errors"] if e["kind"] == "substitution"][0]
check("error timestamp", sub["heard"] == "light" and sub["start"] is not None)
check("low confidence hint", any(u["word"] == "um" for u in s[2]["low_confidence"]))
check("overall WER", rep["overall"]["errors"] == 4, str(rep["overall"]))
md = to_markdown(rep)
check("markdown has scope note", "does NOT measure pronunciation" in md and "| 3 |" in md)
rep_missing = inspect("Hello there. Second sentence here.", {"words": [{"word": " Hello", "start": 0, "end": .3, "probability": .9},
                                                                    {"word": " there", "start": .4, "end": .7, "probability": .9}]})
check("fully missing sentence flagged", rep_missing["sentences"][1]["counts"]["missing"] == 3 and rep_missing["sentences_flagged"] == [1])

# ---- presets (read-only) ----
before = hashlib.sha256(PRESETS_FILE.read_bytes()).hexdigest()
P = load_style_presets()
check("approved presets present", set(P) >= {"signature_podcast_pro", "signature_viral_hook"})
check("podcast preset = v4 seed 1234", P["signature_podcast_pro"]["source_variant"] == "v4_paced_shaped"
      and P["signature_podcast_pro"]["generation"]["seed"] == 1234)
check("hook preset = v0 seed 1234", P["signature_viral_hook"]["source_variant"] == "v0_signature"
      and P["signature_viral_hook"]["generation"]["seed"] == 1234)
check("units", unit_of(P["signature_podcast_pro"]) == "sentence" and unit_of(P["signature_viral_hook"]) == "clip")
check("seed rule", sentence_seed(1234, 2) == 1236 and sentence_seed(1234, 2, 1) == 2236)
import numpy as np  # noqa: E402
w, spans = assemble([np.ones(100, np.float32), np.ones(50, np.float32)], 1000, 0.2)
check("assemble spans", len(w) == 350 and spans == [(0.0, 0.1), (0.3, 0.35)], str(spans))

# ---- take store ----
tmp = ROOT / "cache" / "tmp" / "takes_test"
shutil.rmtree(tmp, ignore_errors=True)
st = TakeStore.create(tmp, "signature_podcast_pro", get_preset("signature_podcast_pro"), ["A.", "B.", "C."], "sentence", "A. B. C.")
for u in range(3):
    st.add_take(u, f"takes/u{u:02d}_a0.wav", sentence_seed(1234, u), 0)
st.set_inspection(0, "u00_a0", {"errors": 0, "low_confidence": 0})
st.set_inspection(1, "u01_a0", {"errors": 2, "low_confidence": 0})
st.set_inspection(2, "u02_a0", {"errors": 1, "low_confidence": 1})
check("flagged units", st.flagged() == [1, 2])
st.approve(2, "u02_a0")  # owner accepts despite ASR flag
plan = st.plan_regeneration(max_attempts=2, max_total=8)
check("approved unit never planned", [p["unit"] for p in plan] == [1] and plan[0]["seed"] == 1234 + 1 + 1000, str(plan))
st.add_take(1, "takes/u01_a1.wav", plan[0]["seed"], 1)
st.set_inspection(1, "u01_a1", {"errors": 0, "low_confidence": 0})
st.auto_select()
check("auto-select better take", st.units[1]["selected"] == "u01_a1")
check("approved selection kept", st.units[2]["selected"] == "u02_a0" and st.locked(2))
st.set_inspection(1, "u01_a1", {"errors": 3, "low_confidence": 0}); st.auto_select()
check("auto-select reverts to fewer errors", st.units[1]["selected"] == "u01_a0")
st.add_take(1, "takes/u01_a2.wav", 3235, 2); st.set_inspection(1, "u01_a2", {"errors": 1, "low_confidence": 0}); st.auto_select()
check("attempt bound respected", st.plan_regeneration(max_attempts=2) == [])
st2 = TakeStore.create(tmp / "p2", "x", get_preset("signature_podcast_pro"), [f"S{i}." for i in range(5)], "sentence", "")
for u in range(5):
    st2.add_take(u, "w", u, 0); st2.set_inspection(u, f"u{u:02d}_a0", {"errors": 1, "low_confidence": 0})
check("total bound respected", len(st2.plan_regeneration(max_attempts=3, max_total=2)) == 2)
st.reject(1, "u01_a0")
check("reject reselects", st.units[1]["selected"] == "u01_a2")
try:
    st.reject(2, "u02_a0"); ok = False
except ValueError:
    ok = True
check("cannot reject approved", ok)
st.save()
re = TakeStore.open(tmp)
check("persistence", re.units[2]["approved"] == "u02_a0" and len(re.data["log"]) > 0)
hook = TakeStore.create(tmp / "hook", "signature_viral_hook", get_preset("signature_viral_hook"), ["whole"], "clip", "whole")
hook.add_take(0, "w", 1234, 0); hook.set_inspection(0, "u00_a0", {"errors": 1, "low_confidence": 0})
check("clip regen seed", hook.plan_regeneration()[0]["seed"] == 2234)
check("presets file unchanged", hashlib.sha256(PRESETS_FILE.read_bytes()).hexdigest() == before)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
