"""Phase 6I-A: Voice Inspector and regeneration reliability (CPU; the engine and Whisper are replaced by fakes).

False positives found in real reports (spoken numbers vs Whisper digits, split "$6" ".95",
"1" ",000", "$1, $3, and $6", they're/their, back up/backup, 42TB, B2) must not count as errors; real errors — including
a missing or extra standalone "And" — must. Outdated results are invalidated; regeneration reinspects, corrects with the
existing selection policy, keeps locked/reviewed sentences, stays bounded and never clears unresolved errors."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice.inspector.report import INSPECTOR_VERSION, inspect
from zerovoice.inspector.takes import TakeStore

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "inspector_reliability"


def asr(*words, prob=0.95):
    """Fake Whisper word list: plain strings or (word, probability)."""
    out, t = [], 0.0
    for w in words:
        w, p = (w, prob) if isinstance(w, str) else w
        out.append({"word": " " + w, "start": round(t, 2), "end": round(t + 0.3, 2), "probability": p}); t += 0.35
    return {"words": out, "model": "fake", "duration": t}


def errs(script, transcript):
    r = inspect(script, transcript)
    return r, [(e["kind"], e["expected"], e["heard"]) for s in r["sentences"] for e in s["errors"]]


# ---------- false positives (equivalent phrasing) ----------
@pytest.mark.parametrize("script,words", [
    ("Seven hundred and forty of them are green.", ("740", "of", "them", "are", "green.")),
    ("A cost eight dollars and forty-five cents per basket.", ("A", "cost", "$8", ".45", "per", "basket.")),
    ("A thousand visitors, one small garden.", ("1", ",000", "visitors,", "one", "small", "garden.")),
    ("Three point seven percent.", ("3", ".7", "percent.")),
    ("At a dollar a ticket, that happens at a hundred and sixty-three guests.",
     ("At", "$1", "a", "ticket,", "that", "happens", "at", "163", "guests.")),
    ("Cheerful, on a ten-dollar lunch.", ("cheerful", "on", "a", "$10", "lunch.")),
    ("Two, four and nine dollars per basket.", ("$2,", "$4,", "and", "$9", "per", "basket.")),
    ("Students back up their photos.", ("Students", "backup", "their", "photos.")),
    ("A disk of forty-two terabytes.", ("A", "disk", "of", "42TB.")),
    ("Second stop: B2 North Platform.", ("Second", "stop", "B", "to", "north", "platform")),
    ("In 2023 we moved.", ("In", "2023", "we", "moved.")),
])
def test_equivalent_phrasing_is_not_an_error(script, words):
    r, e = errs(script, asr(*words))
    assert e == [], e
    assert r["version"] == INSPECTOR_VERSION


def test_homophone_is_a_visible_note_not_an_error():
    r, e = errs("They're dials.", asr("Their", "dials"))
    assert e == []
    s = r["sentences"][0]
    assert [n["kind"] for n in s["notes"]] == ["homophone"] and r["overall"]["homophone"] == 1


def test_heard_text_shows_each_word_once():
    r, _ = errs("Seven hundred and forty of them.", asr("740", "of", "them."))
    assert r["sentences"][0]["heard"] == "740 of them."


# ---------- real errors stay errors ----------
def test_and_is_never_ignored():
    _, e = errs("And then we left.", asr("then", "we", "left."))
    assert e == [("missing", "and", None)]
    _, e = errs("We left.", asr("And", "we", "left."))
    assert e == [("unexpected", None, "and")]
    _, e = errs("Three and six.", asr("three", "six."))                  # list "and" between plain numbers
    assert e == [("missing", "and", None)]
    _, e = errs("Nine hundred ninety.", asr("nine", "hundred", "and", "ninety"))   # number "and" both ways
    assert e == []


@pytest.mark.parametrize("script,words,expect", [
    ("No bottle cap.", ("No", "bottle", "gap."), ("substitution", "cap", "gap")),
    ("Now add it up.", ("now", "up."), ("missing", "add", None)),
    ("We tried it.", ("We", "we", "tried", "it."), ("repeated", None, "we")),
    ("Six dollars.", ("$9.",), ("substitution", "six", "nine")),
])
def test_real_errors_are_detected_and_classified(script, words, expect):
    _, e = errs(script, asr(*words))
    assert expect in e, e


def test_low_confidence_extra_word_is_marked_but_still_counted():
    r, e = errs("We left.", asr(("so", 0.2), "we", "left."))
    assert e == [("unexpected", None, "so")] and r["overall"]["errors"] == 1
    err = r["sentences"][0]["errors"][0]
    assert err["asr_suspect"] is True and err["probability"] == 0.2
    assert r["sentences"][0]["low_confidence"][0]["word"] == "so"


# ---------- project fixtures with a fake engine ----------
TEXTS = ["Seven hundred and forty of them are green.", "There is no bottle cap.", "We tried it twice."]
GOOD = {0: ("740", "of", "them", "are", "green."), 1: ("There", "is", "no", "bottle", "cap."),
        2: ("We", "tried", "it", "twice.")}
BAD = {1: ("There", "is", "no", "bottle", "gap."), 2: ("We", "tried", "it.")}


def _wav(path: Path, n=4800, val=0.1):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full(n, val, np.float32), 24000, subtype="FLOAT")


@pytest.fixture
def project():
    folder = WORK / "p.zvproj"
    shutil.rmtree(WORK, ignore_errors=True)
    s = TakeStore.create(folder, "signature_podcast_pro", {"generation": {"seed": 1234, "sentence_pause_s": 0.32}},
                         TEXTS, "sentence", " ".join(TEXTS))
    for u in range(3):
        rel = f"takes/u{u:02d}_a0.wav"
        _wav(folder / rel)
        s.add_take(u, rel, 1234, 0)
    s.save()
    yield folder
    shutil.rmtree(WORK, ignore_errors=True)


class Mgr:
    unloads = 0

    def unload(self):
        Mgr.unloads += 1


@pytest.fixture
def engine(monkeypatch):
    """Fake generate (writes a take) + transcribe (scripted transcript per take id) inside the worker jobs."""
    from zerovoice.worker import jobs
    script = {}                                     # take id -> words

    def fake_generate(store, plan, mgr, ctx=jobs.NULL):
        made = []
        for p in plan:
            tid = f"u{p['unit']:02d}_a{p['attempt']}"
            rel = f"takes/{tid}.wav"
            _wav(store.folder / rel, val=0.1 + 0.01 * p["attempt"])
            made.append(store.add_take(p["unit"], rel, p["seed"], p["attempt"], select=False))
        store.save()
        return made

    def fake_transcribe(files, out_dir, ctx=jobs.NULL):
        out_dir.mkdir(parents=True, exist_ok=True)
        res = []
        for f in files:
            tid = Path(f).stem
            unit = int(tid[1:3])
            a = asr(*script.get(tid, GOOD[unit]))
            (out_dir / (Path(f).name + ".asr.json")).write_text(json.dumps(a), encoding="utf-8")
            res.append(a)
        return res

    monkeypatch.setattr(jobs, "generate", fake_generate)
    monkeypatch.setattr(jobs, "transcribe", fake_transcribe)
    return jobs, script


def test_number_sentence_passes_and_regeneration_corrects_real_errors(project, engine):
    jobs, script = engine
    script.update({"u01_a0": BAD[1], "u02_a0": BAD[2]})          # u02 also bad on its next take
    script.update({"u02_a1": BAD[2]})
    info = jobs.job_check(Mgr(), jobs.NULL, project=str(project), max_errors=0)
    assert info["flagged"] == [1, 2]                              # sentence 1 (spoken number) is NOT flagged
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=3, max_total=8, max_errors=0)
    sel = {u["index"]: u["selected"] for u in r["units"]}
    assert sel[1] == "u01_a1" and 1 in r["corrected"]            # verified correction selected automatically
    assert sel[2] == "u02_a2" and r["still_flagged"] == []        # u02_a2 is good (default transcript)
    assert r["rounds"] == [[1, 2], [2]]                           # reinspected after every round
    t = {x["id"]: x for x in r["units"][1]["takes"]}
    assert t["u01_a1"]["errors"] == 0 and t["u01_a0"]["errors"] == 1


def test_persistent_errors_stay_flagged_and_bounded(project, engine):
    jobs, script = engine
    for a in range(6):
        script[f"u01_a{a}"] = BAD[1]
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=2, max_total=8, max_errors=0)
    assert r["still_flagged"] == [1] and r["flagged"] == [1] and r["corrected"] == []
    assert len(r["units"][1]["takes"]) == 3                       # attempt 0 + 2 regenerations, no more
    again = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=2, max_total=8, max_errors=0)
    assert again["rounds"] == [] and again["still_flagged"] == [1]   # limit reached: never silently cleared


def test_locked_and_reviewed_sentences_are_kept(project, engine):
    jobs, script = engine
    script.update({"u01_a0": BAD[1], "u02_a0": BAD[2]})
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    jobs.job_decide(Mgr(), jobs.NULL, project=str(project), action="approve", unit=1, take="u01_a0")
    info = jobs.job_decide(Mgr(), jobs.NULL, project=str(project), action="review", unit=2, take="u02_a0")
    assert info["flagged"] == [] and info["reviewed"] == [2]
    u2 = info["units"][2]
    assert u2["reviewed"] and u2["takes"][0]["errors"] == 1          # the error is still reported
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=3, max_total=8, max_errors=0)
    assert r["rounds"] == [] and [len(u["takes"]) for u in r["units"]] == [1, 1, 1]
    # the exception belongs to that take: rejecting it makes the sentence count again
    with pytest.raises(ValueError):
        jobs.job_decide(Mgr(), jobs.NULL, project=str(project), action="review", unit=2, take="u02_a9")
    info = jobs.job_decide(Mgr(), jobs.NULL, project=str(project), action="unreview", unit=2)
    assert info["flagged"] == [2] and info["reviewed"] == []


def test_threshold_is_saved_with_the_project(project, engine):
    jobs, script = engine
    script.update({"u01_a0": BAD[1]})
    assert jobs.job_check(Mgr(), jobs.NULL, project=str(project), max_errors=1)["flagged"] == []
    assert jobs.project_info(str(project))["flagged"] == [] and jobs.project_info(str(project))["max_errors"] == 1


# ---------- stale results ----------
def test_old_results_are_rescored_from_the_saved_transcript(project, engine):
    jobs, script = engine
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    s = TakeStore.open(project)
    old = {"errors": 1, "wer": 0.14, "low_confidence": 0, "detail": "missing 'and'->''", "report": "x"}
    s.set_inspection(0, "u00_a0", old); s.save()                    # what an older inspector stored
    assert TakeStore.open(project).flagged() == [0]
    info = jobs.project_info(str(project))                          # opening the project re-scores it (CPU)
    t = info["units"][0]["takes"][0]
    assert t["errors"] == 0 and info["flagged"] == []
    assert TakeStore.open(project).take(0, "u00_a0")["inspection"]["version"] == INSPECTOR_VERSION


def test_changed_audio_or_missing_transcript_clears_the_result(project, engine):
    jobs, script = engine
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    _wav(project / "takes" / "u01_a0.wav", n=9600)                # the file is not what was inspected
    s = TakeStore.open(project); s.take(2, "u02_a0")["inspection"]["version"] = 1; s.save()
    (project / "asr" / "u02_a0.wav.asr.json").unlink()
    info = jobs.project_info(str(project))
    assert info["units"][1]["takes"][0]["errors"] is None          # not inspected (not "0 errors")
    assert info["units"][2]["takes"][0]["errors"] is None
    r = jobs.job_check(Mgr(), jobs.NULL, project=str(project))     # Inspect All checks them again
    assert r["checked"] == 2 and r["units"][1]["takes"][0]["errors"] == 0


# ---------- UI ----------
def _ui_info(project, jobs):
    info = jobs.project_info(str(project))
    for u in info["units"]:
        for t in u["takes"]:
            t["report"] = str(Path(t["report"])) if t["report"] else None
    return info


def test_inspector_panel_kinds_compare_review_and_fresh_reports(qtbot, project, engine):
    from zerovoice.app.panels.inspector import InspectorPanel, collect_issues
    from zerovoice.project.model import empty_project
    jobs, script = engine
    script.update({"u01_a0": BAD[1], "u02_a0": (("so", 0.2), "We", "tried", "it", "twice.")})
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    info = jobs.job_decide(Mgr(), jobs.NULL, project=str(project), action="review", unit=2, take="u02_a0")
    cache = {}
    data = collect_issues(info, empty_project(), {}, cache)
    kinds = sorted(i["kind"] for i in data["issues"])
    assert kinds == ["low", "substitution", "suspect"]
    assert data["errors"] == 2 and data["reviewed_errors"] == 1     # reviewed error still counted
    p = InspectorPanel(); qtbot.addWidget(p)
    got = []
    p.review.connect(lambda u, t, on: got.append((u, t, on)))
    p.play_unit.connect(lambda u: got.append(("play", u)))
    p.set_data(data, info["flagged"], reviewed=info["reviewed"])
    assert "2/" in p.summary.text() and "reviewed by you: 3" in p.detail.text()
    row = next(r for r, i in enumerate(data["issues"]) if i["kind"] == "substitution")
    p.go(row)
    assert "Expected: There is no bottle cap." in p.compare.text() and "gap." in p.compare.text()
    assert p.b_review.isEnabled() and p.b_review.text() == "✓ Mark reviewed"
    p.b_review.click()
    assert got[-1] == (1, "u01_a0", True)
    row = next(r for r, i in enumerate(data["issues"]) if i["unit"] == 2 and i["kind"] == "suspect")
    p.go(row)
    assert p.b_review.text() == "✗ Remove review"
    p.b_review.click()
    assert got[-1] == (2, "u02_a0", False)
    # a re-scored report is re-read, never served from the cache
    rep_path = Path(info["project"]) / info["units"][1]["takes"][0]["report"]
    d = json.loads(rep_path.read_text(encoding="utf-8")); d["overall"]["errors"] = 0
    for s in d["sentences"]:
        s["errors"] = []
    os.utime(rep_path, ns=(rep_path.stat().st_atime_ns, rep_path.stat().st_mtime_ns + 10**9))
    rep_path.write_text(json.dumps(d), encoding="utf-8")
    assert collect_issues(info, empty_project(), {}, cache)["errors"] == 1


def test_stale_master_is_refreshed_not_played(qtbot, tmp_path, monkeypatch):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    w = MainWindow(AppSettings(tmp_path / "s.ini")); qtbot.addWidget(w)
    calls = []
    monkeypatch.setattr(w, "master_now", lambda: calls.append("master"))
    monkeypatch.setattr(w.gen, "preview", lambda *a, **k: calls.append("preview"))
    w.prod.master_info = {"output": str(tmp_path / "m.wav"), "report": {}, "project": object()}   # other timeline
    w.ab_master()
    assert calls == ["master"]
    # after Regenerate Flagged: an existing master is refreshed once the new takes are on the timeline
    calls.clear()
    monkeypatch.setattr(type(w.editor.project), "length", property(lambda self: 48000))
    w._remaster_after, w._auto_stage = True, "regenerated"
    w._after_job()
    assert calls == ["master"] and w._auto_stage is None
    w.close()


# ---------- follow-up: script check, outcome text, timeline/inspection mismatch ----------
def test_script_check_names_damaged_text_without_changing_it():
    from zerovoice.text import delivery_hints, script_problems
    s = "Along the busy streets of everydaFirst stop. We can follow the path. y life to the end."
    kinds = [p["kind"] for p in script_problems(s)]
    assert kinds[:2] == ["joined", "broken"] and "everydaFirst" in script_problems(s)[0]["text"]
    assert script_problems("Watch YouTube on an iPhone or macOS, a cat and I.") == []
    assert any(h["kind"] == "script" for h in delivery_hints(s))


def test_outcome_text_and_project_info(project, engine):
    from zerovoice.app.panels.inspector import regen_text
    jobs, script = engine
    for a in range(3):
        script[f"u01_a{a}"] = BAD[1]
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=2, max_total=8, max_errors=0)
    o = r["units"][1]["regen"]
    assert o["result"] == "unchanged" and o["new_takes"] == 2 and o["same_error_every_take"]
    assert "not corrected" in regen_text(o) and "every new take" in regen_text(o)
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=2, max_total=8, max_errors=0)
    assert "attempt limit" in regen_text(r["units"][1]["regen"])
    assert "script_problems" in r["units"][0]


def test_mismatch_when_timeline_plays_another_take(project, engine):
    from zerovoice.app.panels.inspector import collect_issues
    from zerovoice.project.model import Clip, empty_project
    jobs, script = engine
    script.update({"u01_a0": BAD[1]})
    info = jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    t = info["units"][1]["takes"][0]
    p = empty_project()
    p = p.with_track(p.tracks[0].with_clips([Clip("OLDKEY", 0, 48000, 0, id="unit1")]))
    d = collect_issues(info, p, {t["play"]: {"key": "NEWKEY"}})
    assert d["mismatch"] == [1] and all(i["mismatch"] for i in d["issues"] if i["unit"] == 1)


# ---------- edited timeline clips: inspection always matches the audio on the timeline ----------
def test_intact_clip_replaced_keeping_position_and_gain_split_clip_kept():
    from zerovoice.project import edit_ops as E
    from zerovoice.project.model import Clip, empty_project
    p = empty_project(); tid = p.tracks[0].id
    p = p.with_track(p.tracks[0].with_clips([Clip("A0", 0, 1000, 0, id="unit0"),
                                             Clip("B0", 0, 1000, 5000, gain=0.5, id="unit1")]))   # moved + gain
    q, skipped = E.apply_unit_takes(p, tid, {1: {"key": "B1", "frames": 1200}}, 100)
    c = next(c for c in q.tracks[0].clips if c.id == "unit1")
    assert skipped == [] and (c.source, c.length, c.position, c.gain) == ("B1", 1200, 5000, 0.5)
    s = E.split(p, 5500)                                       # split sentence 2: its unit id is gone
    q, skipped = E.apply_unit_takes(s, tid, {1: {"key": "B1", "frames": 1200}}, 100, {1: {"B0", "B1"}})
    assert skipped == [1] and q == s                           # old audio and edits untouched


def test_worker_keeps_the_take_on_the_timeline_and_records_the_better_one(project, engine):
    jobs, script = engine
    script.update({"u01_a0": BAD[1]})
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    hold = {"1": "u01_a0"}                                     # sentence 2 is split on the timeline (JSON keys)
    r = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=3, max_total=8, max_errors=0,
                            hold=hold)
    u = r["units"][1]
    assert u["selected"] == "u01_a0" and 1 in r["flagged"]     # inspection = the audio really heard
    assert u["held"]["take"] == "u01_a1" and u["held"]["errors"] == 0 and u["held"]["current_errors"] == 1
    assert r["rounds"] == [[1]] and len(u["takes"]) == 2       # no more attempts once a usable take exists
    assert u["regen"]["result"] == "held"
    r = jobs.job_check(Mgr(), jobs.NULL, project=str(project), hold=hold)
    assert r["units"][1]["selected"] == "u01_a0"               # Inspect All does not switch it either
    r = jobs.job_check(Mgr(), jobs.NULL, project=str(project), hold={})   # edits undone: normal policy again
    assert r["units"][1]["selected"] == "u01_a1" and not r["units"][1]["held"] and r["flagged"] == []


def test_inspector_explains_a_held_take(project, engine):
    from zerovoice.app.panels.inspector import InspectorPanel, collect_issues
    from zerovoice.project.model import empty_project
    jobs, script = engine
    script.update({"u01_a0": BAD[1]})
    jobs.job_check(Mgr(), jobs.NULL, project=str(project))
    info = jobs.job_regenerate(Mgr(), jobs.NULL, project=str(project), max_attempts=1, max_total=8, max_errors=0,
                               hold={"1": "u01_a0"})
    data = collect_issues(info, empty_project(), {})
    assert data["errors"] == 1                                  # the held (heard) take's error, not the new take's 0
    p = InspectorPanel(); p.set_data(data, info["flagged"])
    p.go(next(r for r, i in enumerate(data["issues"]) if i["unit"] == 1))
    t = p.compare.text()
    assert "not applied" in t and "split or trimmed" in t and "u01_a1" in t and "u01_a0" in t


# ---------- script text integrity ----------
def test_paste_inside_a_word_warns_and_changes_nothing_else(qtbot):
    from PySide6.QtCore import QMimeData
    from zerovoice.app.panels.script import ScriptEdit
    e = ScriptEdit(); qtbot.addWidget(e)
    orig = "Along the busy streets of everyday life to the extragreen."
    block = "First stop: Harbour Market. We can follow the path.\n"
    e.setPlainText(orig)
    got = []
    e.paste_joined.connect(got.append)
    c = e.textCursor(); c.setPosition(orig.index("everyday") + 7); e.setTextCursor(c)   # cursor inside "everyday"
    m = QMimeData(); m.setText(block)
    e.insertFromMimeData(m)
    k = orig.index("everyday") + 7
    assert e.toPlainText() == orig[:k] + block + orig[k:]      # exactly the paste, nothing else changed
    assert got and "everydaFirst" in got[0]
    e.setPlainText(orig); got.clear()
    c = e.textCursor(); c.setPosition(len(orig)); e.setTextCursor(c)   # at the end: no warning
    m = QMimeData(); m.setText(" More text."); e.insertFromMimeData(m)
    assert got == [] and e.toPlainText() == orig + " More text."


@pytest.mark.parametrize("script", [
    "Line one ends here\nline two starts here.",                    # line break inside a sentence
    "First paragraph.\r\n\r\nSecond paragraph,\twith a tab.",
    "Dr. Smith met Mr. Jones. They talked.\n\nThen they left!",
    "Numbers: 1,000 and $6.95.\nNext line… and more?",
])
def test_sentence_splitting_never_joins_or_drops_words(script):
    from zerovoice.text import split_sentences
    assert " ".join(split_sentences(script)).split() == script.split()
