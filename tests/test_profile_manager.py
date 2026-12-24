"""Phase 6M-A/B: Voice Profile Manager and 15 favourites (CPU; temporary store, no model, no private data)."""
import json
import shutil
from pathlib import Path

import pytest

from zerovoice.presets import load_style_presets
from zerovoice.user_presets import SLOTS, PresetError, UserPresets

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "profile_manager"
SIG = "owner/owner_signature"
PERF = "owner/signature_dramatic_reveal"
VOICES = [{"id": SIG, "name": "Owner Signature Voice", "default": True, "consent": True, "engine": "qwen3tts",
           "language": "English", "group": "voice", "kind": "factory", "protected": True},
          {"id": PERF, "name": "Signature Dramatic Reveal", "default": False, "consent": True, "engine": "qwen3tts",
           "language": "English", "group": "performance", "kind": "factory", "protected": True}]


@pytest.fixture
def work():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    yield WORK
    shutil.rmtree(WORK, ignore_errors=True)


def full(store) -> dict:
    base = next(iter(store.factory))
    return {"base": base, "voice": PERF, "params": {"temperature": 0.7, "top_p": 0.9}, "accent": "signature",
            "seed": 4321, "mastering": {"preset": "podcast_pro", "channels": "mono"},
            "post": {"sentence_pause_s": 0.4, "paragraph_pause_s": 0.9, "section_pause_s": 1.2, "speed": 1.05,
                     "gain_db": 1.5, "pitch_st": -0.5, "bass_db": 2.0, "mid_db": -1.0, "treble_db": 1.0,
                     "presence_db": 2.5, "deess": 0.3, "peak_protect": False}}


# ---------- store: persistence, protection, favourites ----------
def test_profiles_and_favourites_persist_across_restarts(work):
    st = UserPresets(work / "p.json")
    pid = st.create("Doc Warm", full(st))
    st.set_favorite(0, pid); st.set_favorite(14, "voice:" + SIG); st.set_favorite(3, next(iter(st.factory)))
    st.set_default(pid)
    again = UserPresets(work / "p.json")                                     # "restart"
    d = again.get(pid)
    assert {k: d[k] for k in full(st)} == full(st)                           # every saved setting restored
    assert again.favorites[0] == pid and again.favorites[14] == "voice:" + SIG and again.default == pid
    assert len(again.favorites) == SLOTS == 15


def test_old_store_files_still_load(work):
    (work / "p.json").write_text(json.dumps({"format": 1, "presets": {"user_x": {
        "name": "Old", "base": next(iter(load_style_presets())), "voice": None, "params": {}, "post": {"speed": 1.1},
        "accent": "signature"}}}), encoding="utf-8")
    st = UserPresets(work / "p.json")
    assert st.get("user_x")["post"] == {"speed": 1.1} and st.favorites == [None] * 15 and st.default is None
    st.set_favorite(1, "user_x")
    assert json.loads((work / "p.json").read_text(encoding="utf-8"))["presets"]["user_x"]["name"] == "Old"


def test_protected_profiles_cannot_change(work):
    st = UserPresets(work / "p.json")
    f = next(iter(st.factory))
    for op in (lambda: st.update(f, full(st)), lambda: st.rename(f, "X"), lambda: st.delete(f),
               lambda: st.delete("voice:" + SIG)):
        with pytest.raises(PresetError):
            op()
    assert st.is_protected(f) and st.is_protected("voice:" + SIG)
    copy = st.duplicate(f)                                                   # duplicate → editable custom
    st.update(copy, full(st)); st.rename(copy, "Mine")
    assert not st.is_protected(copy) and st.get(f)["post"] == {}             # factory unchanged


def test_favourite_assign_move_clear_and_delete(work):
    st = UserPresets(work / "p.json")
    a, b = st.create("A", full(st)), st.create("B", full(st))
    st.set_favorite(0, a); st.set_favorite(1, b)
    st.move_favorite(0, 1)                                                   # rearrange = swap
    assert st.favorites[:2] == [b, a]
    st.move_favorite(1, 9)                                                   # onto an empty slot = move
    assert st.favorites[1] is None and st.favorites[9] == a
    st.set_favorite(9, b)                                                    # replace
    assert st.favorites[9] == b
    st.set_favorite(9, None)                                                 # clear
    st.set_favorite(4, b); st.set_default(b)
    st.delete(b)                                                             # favourites / default follow
    assert b not in st.favorites and st.default is None
    for bad in (lambda: st.set_favorite(15, a), lambda: st.set_favorite(-1, a), lambda: st.set_favorite(0, "nope"),
                lambda: st.create("x", {**full(st), "seed": -5}),
                lambda: st.create("y", {**full(st), "mastering": {"channels": "5.1"}})):
        with pytest.raises(PresetError):
            bad()


def test_projects_keep_their_settings_when_a_profile_changes(work, monkeypatch):
    """A project holds its own copy: updating/deleting the profile never touches it (nor regenerates)."""
    from zerovoice.worker import jobs
    st = UserPresets(work / "p.json")
    pid = st.create("P", full(st))
    made = []
    monkeypatch.setattr(jobs, "generate", lambda store, plan, *a, **k: made.append(plan) or [])
    monkeypatch.setattr(jobs, "check", lambda *a, **k: None)
    monkeypatch.setattr(jobs, "resolve", lambda v: {"id": v})
    p = st.get(pid)
    proj = work / "x.zvproj"
    jobs.job_project_new(None, jobs.NULL, project=str(proj), preset=p["base"], script="One. Two.", voice=p["voice"],
                         params=p["params"], post=p["post"], seed=p["seed"], inspect=False)
    snap = {f.name: f.read_bytes() for f in proj.glob("*.json")}
    assert json.loads(next(iter(snap.values())))["base_seed"] == 4321 and made[0][1]["seed"] == 4322
    st.update(pid, {**full(st), "seed": 1, "post": {"speed": 1.3}}); st.delete(pid)
    assert {f.name: f.read_bytes() for f in proj.glob("*.json")} == snap and len(made) == 1
    jobs.job_project_new(None, jobs.NULL, project=str(work / "y.zvproj"), preset=p["base"], script="One.",
                         voice=SIG, inspect=False)                          # no profile seed: the style's seed
    sty = load_style_presets()[p["base"]]["generation"]["seed"]
    assert json.loads(next((work / "y.zvproj").glob("*.json")).read_text(encoding="utf-8"))["base_seed"] == sty


# ---------- main window: one-click loading, restoration, no silent changes ----------
@pytest.fixture
def win(work, qtbot, monkeypatch):
    import zerovoice.user_presets as up
    monkeypatch.setattr(up.UserPresets.__init__, "__defaults__", (work / "p.json", None))
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings

    def make():
        w = MainWindow(AppSettings(work / "s.ini"), start_worker=False)
        qtbot.addWidget(w)
        w._set_presets({"styles": {k: {**v, "name": v.get("name") or k} for k, v in load_style_presets().items()}})
        w._set_voices([dict(v) for v in VOICES])
        qtbot.wait(20)
        calls = []
        for name in ("generate", "new_take", "set_delivery", "regenerate"):
            if hasattr(w.gen, name):
                monkeypatch.setattr(w.gen, name, lambda *a, n=name, **k: calls.append(n) or False)
        w.calls = calls
        return w
    return make


def test_favourite_click_restores_every_setting_and_changes_nothing(win):
    w = win()
    st = w.expert.store
    base = list(st.factory)[1]
    w.style_combo.setCurrentIndex(w.style_combo.findData(base))
    w.voice_combo.setCurrentIndex(w.voice_combo.findData(PERF))
    w.expert.set_params({"temperature": 0.7, "top_p": 0.9})
    w.expert.set_post({"sentence_pause_s": 0.4, "speed": 1.05, "gain_db": 1.5, "pitch_st": -0.5})
    w.studio.set_values({"bass_db": 2.0, "presence_db": 2.5, "deess": 0.3, "peak_protect": False})
    w.mastering.channels.setCurrentIndex(w.mastering.channels.findData("mono"))
    w.active_seed = 4321
    saved = w.current_profile()
    pid = st.create("Mine", saved)
    st.set_favorite(6, pid)
    w.load_signature()                                                        # everything back to the original
    assert w.voice_combo.currentData() == SIG and w.current_post() == {} and w.expert.params() == {}
    assert w.active_seed is None
    w.favs.slots[6].click()                                                   # one click
    now = w.current_profile()
    assert {k: now[k] for k in ("base", "voice", "params", "post", "accent", "seed")} == \
           {k: saved[k] for k in ("base", "voice", "params", "post", "accent", "seed")}
    assert now["mastering"]["channels"] == "mono"
    w._update_profile_state()
    assert w.active_ref == pid and "Unsaved" not in w.favs.state.text() and w.favs.slots[6].isChecked()
    w.favs.slots[6].click()                                                   # loading again: absolute, not stacked
    assert w.current_post() == saved["post"]
    assert w.calls == []                                                      # nothing generated / applied
    w.studio.set_values({"bass_db": 3.0}); w._update_profile_state()
    assert "Unsaved" in w.favs.state.text() and w.favs.b_upd.isEnabled()
    w.profile_update(); w._update_profile_state()
    assert st.get(pid)["post"]["bass_db"] == 3.0 and "Unsaved" not in w.favs.state.text()


def test_voice_only_favourite_and_protection_in_the_ui(win):
    w = win()
    st = w.expert.store
    st.set_favorite(0, "voice:" + PERF)
    w.expert.set_params({"temperature": 0.6})
    w.favs.slots[0].click()
    assert w.voice_combo.currentData() == PERF and w.expert.params() == {"temperature": 0.6}   # only the voice
    f = next(iter(st.factory))
    w.load_profile(f); w._update_profile_state()
    assert not w.favs.b_upd.isEnabled()                                       # protected: no Update
    w.expert.set_params({"temperature": 0.5}); w._update_profile_state()
    assert "Unsaved" in w.favs.state.text() and not w.favs.b_upd.isEnabled()
    w.load_signature(); w._update_profile_state()
    assert w.favs.b_sig.isChecked() and "Signature" in w.favs.active.text()


def test_default_profile_loads_at_startup(win, qtbot):
    w = win()
    st = w.expert.store
    w.voice_combo.setCurrentIndex(w.voice_combo.findData(PERF))
    pid = st.create("Startup", w.current_profile())
    st.set_default(pid)
    w2 = win()
    qtbot.waitUntil(lambda: w2.active_ref == pid, timeout=3000)
    assert w2.voice_combo.currentData() == PERF and w2.calls == []


def test_manager_lists_and_protects(win, qtbot):
    from zerovoice.app.panels.profiles import ProfileManager
    w = win()
    st = w.expert.store
    pid = st.create("Zed custom", w.current_profile())
    d = ProfileManager(st, VOICES); qtbot.addWidget(d)
    refs = [d.list.item(i).data(0x0100) for i in range(d.list.count())]
    assert "voice:" + SIG in refs and pid in refs and all(f in refs for f in st.factory)
    d.search.setText("zed")
    assert [d.list.item(i).data(0x0100) for i in range(d.list.count()) if d.list.item(i).data(0x0100)] == [pid]
    d.search.clear(); d.select_ref("voice:" + SIG)
    assert not d.b["delete"].isEnabled() and not d.b["rename"].isEnabled() and d.b["assign"].isEnabled()
    d.slot.setCurrentIndex(12); d.b["assign"].click()
    assert st.favorites[12] == "voice:" + SIG
    d.select_ref(pid)
    assert d.b["delete"].isEnabled()
    d.b["default"].click()
    assert st.default == pid
