"""Phase 6L-F: Signature performance profiles (CPU; the engine is a fake, no GPU, no private voice data needed)."""
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf

from zerovoice import postfx
from zerovoice.inspector.takes import TakeStore

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "perf_profiles"
TEXTS = ["The hook comes first.", "Then the narration explains.", "Here is the reveal!", "Thanks for watching."]


@pytest.fixture
def project():
    folder = WORK / "p.zvproj"
    shutil.rmtree(WORK, ignore_errors=True)
    s = TakeStore.create(folder, "signature_podcast_pro", {"generation": {"seed": 1234, "sentence_pause_s": 0.32}},
                         TEXTS, "sentence", " ".join(TEXTS))
    s.data["voice"] = "owner/owner_signature"
    for u in range(len(TEXTS)):
        rel = f"takes/u{u:02d}_a0.wav"
        (folder / "takes").mkdir(parents=True, exist_ok=True)
        sf.write(folder / rel, np.full(4800, 0.1, np.float32), 24000, subtype="FLOAT")
        s.add_take(u, rel, 1234 + u, 0)
    s.save()
    yield folder
    shutil.rmtree(WORK, ignore_errors=True)


@pytest.fixture
def worker(monkeypatch):
    """Real jobs.generate with a fake engine: records which voice prompt rendered each sentence."""
    from zerovoice import presets
    from zerovoice.worker import jobs
    used = []
    monkeypatch.setattr(jobs, "resolve", lambda v: {"id": v, "prompt_path": v})

    def fake_render(eng, items, text, seed, trim=True, **_):
        used.append((items, text, seed))
        return np.full(4800, 0.2, np.float32), 24000
    monkeypatch.setattr(presets, "render_sentence", fake_render)
    mgr = NS(engine=lambda: object(), prompt=lambda v: f"PROMPT[{v}]", last_used=0, unload=lambda: None)
    return jobs, mgr, used


def test_section_pause_only_where_the_profile_changes():
    v = ["a", "a", "b", "b", "a"]
    assert postfx.unit_pauses(5, 0.32, {}, [], None, v) == [0.32] * 5                  # off by default: unchanged
    got = postfx.unit_pauses(5, 0.32, {"section_pause_s": 0.8}, [], {3: {"pause_after_s": 0.1}}, v)
    assert got == [0.32, 0.8, 0.32, 0.1, 0.32]                                         # sentence override wins
    assert postfx.unit_pauses(3, 0.32, {"section_pause_s": 0.8}, [], None, None) == [0.32] * 3
    with pytest.raises(postfx.PostError):
        postfx.normalize({"section_pause_s": 9})


def test_assignment_persists_and_shows_in_project_info(project, worker):
    jobs, mgr, _ = worker
    info = jobs.job_set_delivery(mgr, jobs.NULL, project=str(project), post={"section_pause_s": 0.8},
                                 units={"0": {"voice": "owner/signature_cinematic_hook"},
                                        "2": {"voice": "owner/signature_dramatic_reveal"}})
    s = TakeStore.open(project)                                                         # save / load
    assert [u.get("voice") for u in s.units] == ["owner/signature_cinematic_hook", None,
                                                 "owner/signature_dramatic_reveal", None]
    u = info["units"]
    assert [x["voice_effective"] for x in u] == ["owner/signature_cinematic_hook", "owner/owner_signature",
                                                 "owner/signature_dramatic_reveal", "owner/owner_signature"]
    assert [x["pause_after_s"] for x in u] == [0.8, 0.8, 0.8, 0.32]
    assert all(t["voice"] == "owner/owner_signature" for x in u for t in x["takes"])    # old takes: project voice
    info = jobs.job_set_delivery(mgr, jobs.NULL, project=str(project),                  # clearing / same as project
                                 units={"0": {"voice": None}, "2": {"voice": "owner/owner_signature"}})
    assert all(x["voice"] is None for x in info["units"])
    info = jobs.job_set_delivery(mgr, jobs.NULL, project=str(project), units={"1": {"post": {"gain_db": 1.0}}})
    assert info["units"][1]["voice"] is None                                            # other edits keep it unset


def test_regeneration_uses_the_assigned_profile_and_touches_nothing_else(project, worker):
    jobs, mgr, used = worker
    jobs.job_set_delivery(mgr, jobs.NULL, project=str(project), units={"2": {"voice": "owner/signature_dramatic_reveal"}})
    s = TakeStore.open(project); s.approve(3, "u03_a0"); s.save()                       # approved: never touched
    before = {u["index"]: u["selected"] for u in s.units}
    info = jobs.job_generate_units(mgr, jobs.NULL, project=str(project), units=[2, 3], inspect=False, select_new=True)
    assert used == [("PROMPT[owner/signature_dramatic_reveal]", TEXTS[2], 1234 + 2 + 1000)]
    assert info["skipped_locked"] == [3]
    sel = {u["index"]: u["selected"] for u in info["units"]}
    assert sel[2] == "u02_a1" and {k: v for k, v in sel.items() if k != 2} == {k: v for k, v in before.items() if k != 2}
    t = next(t for t in info["units"][2]["takes"] if t["id"] == "u02_a1")
    assert t["voice"] == "owner/signature_dramatic_reveal"
    used.clear()
    jobs.job_generate_units(mgr, jobs.NULL, project=str(project), units=[0], inspect=False)
    assert used[0][0] == "PROMPT[owner/owner_signature]"                                # unassigned: project voice
    assert TakeStore.open(project).units[0]["selected"] == "u00_a0"                     # default: selection kept


def test_mixed_generation_renders_each_sentence_with_its_profile(project, worker):
    jobs, mgr, used = worker
    for u, v in ((0, "owner/signature_cinematic_hook"), (2, "owner/signature_dramatic_reveal")):
        jobs.job_set_delivery(mgr, jobs.NULL, project=str(project), units={str(u): {"voice": v}})
    s = TakeStore.open(project)
    plan = [{"unit": u, "attempt": 5, "seed": 1, "text": TEXTS[u]} for u in range(4)]
    jobs.generate(s, plan, mgr)
    assert [p for p, _, _ in used] == ["PROMPT[owner/signature_cinematic_hook]", "PROMPT[owner/owner_signature]",
                                       "PROMPT[owner/signature_dramatic_reveal]", "PROMPT[owner/owner_signature]"]


def test_undo_state_and_stale_detection():
    from zerovoice.app.generation import Generation, delivery_state
    info = {"units": [{"index": 0, "voice": "x/p", "voice_effective": "x/p", "selected": "u00_a0", "approved": False,
                       "takes": [{"id": "u00_a0", "voice": "x/base"}]},
                      {"index": 1, "voice": None, "voice_effective": "x/base", "selected": "u01_a0", "approved": False,
                       "takes": [{"id": "u01_a0", "voice": "x/base"}]},
                      {"index": 2, "voice": "x/p", "voice_effective": "x/p", "selected": "u02_a0", "approved": True,
                       "takes": [{"id": "u02_a0", "voice": "x/base"}]}]}
    assert delivery_state(info)["units"]["0"]["voice"] == "x/p"                         # undo restores the profile
    assert Generation.stale_performance(NS(info=info), info) == [0]           # approved one never re-made


def test_profile_listing_order_protection_and_integrity(tmp_path):
    from zerovoice.voices import FAVORITE_SLOTS, VoiceError, list_voices, resolve
    sig = tmp_path / "owner" / "signature"; sig.mkdir(parents=True)
    (tmp_path / "owner" / "consent.md").write_text("ok", encoding="utf-8")
    for name, d in (("owner_signature", {"name": "Owner Signature Voice", "default": True}),
                    ("signature_cinematic_hook", {"name": "Signature Cinematic Hook", "group": "performance",
                                                  "kind": "factory", "protected": True, "sort": 20}),
                    ("signature_american", {"name": "Signature American", "group": "performance", "kind": "factory",
                                            "protected": True, "sort": 10}),
                    ("my_custom", {"name": "My Custom"})):
        (sig / f"{name}.prompt.pt").write_bytes(name.encode())
        import hashlib
        d = {**d, "prompt_file": f"{name}.prompt.pt", "prompt_sha256": hashlib.sha256(name.encode()).hexdigest()}
        (sig / f"{name}.json").write_text(json.dumps(d), encoding="utf-8")
    vs = list_voices(tmp_path)
    assert [v["id"] for v in vs] == ["owner/owner_signature", "owner/my_custom", "owner/signature_american",
                                     "owner/signature_cinematic_hook"]                  # default stays first
    assert vs[0]["protected"] and vs[2]["protected"] and not vs[1]["protected"] and vs[2]["kind"] == "factory"
    assert resolve("owner/signature_american", tmp_path)["prompt_path"].endswith("signature_american.prompt.pt")
    (sig / "signature_american.prompt.pt").write_bytes(b"changed")
    with pytest.raises(VoiceError):                                                      # tampered prompt refused
        resolve("owner/signature_american", tmp_path)
    assert FAVORITE_SLOTS == 15


def test_script_selection_maps_to_sentences(qtbot):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.panels.script import ScriptEdit, norm
    e = ScriptEdit(); qtbot.addWidget(e)
    text = "The hook comes first.\n\nThen the narration explains. Here is the reveal! Thanks for watching."
    e.setPlainText(text)
    w = NS(script=e, _norm=norm, gen=NS(info={"units": [{"index": i, "text": t} for i, t in enumerate(TEXTS)]}))
    f = MainWindow._script_units.__get__(w)
    c = e.textCursor(); c.setPosition(text.index("narration")); e.setTextCursor(c)
    assert f() == [1]
    c.setPosition(text.index("narration")); c.setPosition(text.index("reveal"), c.MoveMode.KeepAnchor)
    e.setTextCursor(c)
    assert f() == [1, 2]
    assert e.toPlainText() == text


@pytest.mark.skipif(not (ROOT / "benchmarks" / "performance_6le.py").is_file(), reason="private benchmark")
def test_demo_take_files_never_collide_across_demos():
    """6L-E regression: both demos named their takes s00_a0.wav..., so one Whisper result overwrote the other."""
    spec = importlib.util.spec_from_file_location("perf6le", ROOT / "benchmarks" / "performance_6le.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    out = Path("X")
    names = [m.take_path(out, d, u["index"], k).name for d, demo in m.DEMOS.items() for u in m.units(demo)
             for k in range(m.MAX_ATTEMPTS)]
    assert len(names) == len(set(names))                     # ASR files are asr/<name>.asr.json in ONE folder
    assert all(n.startswith(tuple(m.DEMOS)) for n in names)
