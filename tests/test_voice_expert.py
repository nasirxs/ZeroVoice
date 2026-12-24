"""Phase 6B: post-processing, delivery, accent-take rules, custom presets, voice profiles, Voice Expert UI (no GPU)."""
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from zerovoice import postfx
from zerovoice.inspector.takes import TakeStore
from zerovoice.presets import assemble, load_style_presets
from zerovoice.project import edit_ops as E
from zerovoice.project.model import empty_project
from zerovoice.text import delivery_hints, paragraph_ends, split_sentences

SR = 24000
# personal presets when present, else the public factory presets
PODCAST = next(k for k in load_style_presets() if k.endswith("podcast_pro"))
HOOK = next(k for k in load_style_presets() if k.endswith("viral_hook"))


def tone(f=220.0, s=1.0, sr=SR, amp=0.4):
    t = np.arange(int(s * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def dominant(w, sr=SR):
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w))))
    return np.fft.rfftfreq(len(w), 1 / sr)[np.argmax(spec)]


# ---------------- postfx ----------------
def test_settings_validation_and_defaults():
    assert postfx.compact({}) == {} and postfx.is_identity(postfx.effective_audio({}))
    assert postfx.compact({"speed": 1.0, "trim_db": None}) == {}
    assert postfx.compact({"speed": 1.1}) == {"speed": 1.1}
    for bad in ({"speed": 3}, {"pitch_st": 12.5}, {"gain_db": float("nan")}, {"emotion": 1}, {"speed": True}):
        with pytest.raises(postfx.PostError):
            postfx.normalize(bad)
    with pytest.raises(postfx.PostError):
        postfx.normalize_unit({"trim_db": -40})          # not a sentence-level setting
    assert postfx.effective_audio({"speed": 1.1}, {"speed": 0.9, "pause_after_s": 1})["speed"] == 0.9
    assert postfx.settings_key({"speed": 1.1}) != postfx.settings_key({"speed": 1.2})


def test_pauses_default_to_the_preset_and_follow_paragraphs():
    script = "One. Two.\n\nThree. Four.\n\nFive."
    assert split_sentences(script) == ["One.", "Two.", "Three.", "Four.", "Five."]
    assert paragraph_ends(script) == [1, 3]
    assert postfx.unit_pauses(5, 0.32, {}, [1, 3]) == [0.32] * 5            # defaults: the approved fixed pause
    assert postfx.unit_pauses(5, 0.32, {"sentence_pause_s": 0.5}, [1, 3]) == [0.5] * 5
    assert postfx.unit_pauses(5, 0.32, {"paragraph_pause_s": 1.0}, [1, 3]) == [0.32, 1.0, 0.32, 1.0, 0.32]
    assert postfx.unit_pauses(5, 0.32, {}, [1, 3], {2: {"pause_after_s": 0.0}})[2] == 0.0


def test_processing_speed_pitch_gain_trim_are_real_and_never_touch_the_input():
    w = tone(220, 2.0)
    orig = w.copy()
    fast = postfx.process(w, SR, {"speed": 1.25})
    assert abs(len(fast) / len(w) - 1 / 1.25) < 0.03                       # tempo
    assert abs(dominant(fast) - 220) < 4                                    # pitch preserved
    up = postfx.process(w, SR, {"pitch_st": 2.0})
    assert abs(len(up) / len(w) - 1) < 0.03                                 # duration preserved
    assert abs(dominant(up) / 220 - 2 ** (2 / 12)) < 0.02                   # +2 semitones
    loud = postfx.process(w, SR, {"gain_db": 6.0})
    assert abs(np.max(np.abs(loud)) / np.max(np.abs(w)) - 10 ** (6 / 20)) < 0.01
    padded = np.concatenate([np.zeros(SR, np.float32), w, np.zeros(SR, np.float32)])
    trimmed = postfx.process(padded, SR, {"trim_db": -40.0})
    assert len(w) <= len(trimmed) <= len(w) + 0.1 * SR
    same = postfx.process(w, SR, {})
    assert np.array_equal(same, w) and same is not w
    assert np.array_equal(w, orig)


def test_assemble_and_layout_with_equal_pauses_are_bit_identical():
    pieces = [tone(200, 0.5), tone(300, 0.7), tone(400, 0.3)]
    a, sa = assemble(pieces, SR, 0.32)
    b, sb = assemble(pieces, SR, [0.32, 0.32, 0.32])
    assert np.array_equal(a, b) and sa == sb
    c, sc = assemble(pieces, SR, [0.0, 1.0, 0.0])
    assert sc[1][0] == pytest.approx(0.5) and sc[2][0] == pytest.approx(0.5 + 0.7 + 1.0)
    p = empty_project()
    items = [{"unit": i, "key": f"k{i}", "native_len": len(x), "native_sr": SR, "frames": len(x) * 2, "label": ""}
             for i, x in enumerate(pieces)]
    one = E.layout_voice(p, p.tracks[0].id, items, 0.32)
    per = E.layout_voice(p, p.tracks[0].id, items, {0: 0.32, 1: 0.32, 2: 0.32})
    assert one == per
    var = E.layout_voice(p, p.tracks[0].id, items, {0: 0.0, 1: 1.0})
    c0, c1, c2 = var.tracks[0].clips
    assert c1.position == c0.end and c2.position == c1.end + 48000


def test_text_hints_are_advice_only():
    script = ("This sentence goes on and on without any pause at all because nobody thought about breathing while "
              "reading it aloud here today again\n\nAMAZING news!! Great.")
    kinds = {h["kind"] for h in delivery_hints(script)}
    assert {"breath", "end", "energy", "caps"} <= kinds
    assert delivery_hints("Hello there. How are you?") == []


# ---------------- take store: accent takes ----------------
def _store(tmp_path, n=2, preset=PODCAST):
    from zerovoice.presets import get_preset
    units = [f"Sentence number {i}." for i in range(n)]
    st = TakeStore.create(tmp_path / "p.zvproj", preset, get_preset(preset), units, "sentence", " ".join(units))
    (st.folder / "takes").mkdir()
    for i in range(n):
        rel = f"takes/u{i:02d}_a0.wav"
        sf.write(st.folder / rel, tone(200 + 50 * i, 0.6), SR, subtype="FLOAT")
        st.add_take(i, rel, 1234 + i, 0)
    st.save()
    return st


def test_accent_takes_are_never_selected_automatically(tmp_path):
    st = _store(tmp_path, 1)
    st.add_take(0, "takes/u00_us1.wav", 6234, -1, take_id="u00_us1", select=False, accent="us")
    st.set_inspection(0, "u00_a0", {"errors": 2, "low_confidence": 0})
    st.set_inspection(0, "u00_us1", {"errors": 0, "low_confidence": 0})
    st.auto_select()
    assert st.units[0]["selected"] == "u00_a0"              # the better-scoring accent take is ignored
    st.units[0]["selected"] = "u00_us1"                     # the user chose it: it is kept
    st.auto_select()
    assert st.units[0]["selected"] == "u00_us1"
    assert st.plan_regeneration(3)[0]["attempt"] == 1 if st.flagged() else True


# ---------------- worker jobs without the GPU ----------------
def test_set_delivery_is_non_destructive_and_reversible(tmp_path):
    from zerovoice.worker import jobs as J
    st = _store(tmp_path, 3)
    st.data["script"] = "Sentence number 0. Sentence number 1.\n\nSentence number 2."
    st.save()
    raw = {t["wav"]: hashlib.sha256((st.folder / t["wav"]).read_bytes()).hexdigest()
           for u in st.units for t in u["takes"]}
    base = J.job_assemble(None, J.NULL, str(st.folder), master=False)
    base_audio = sf.read(base["native"], dtype="float32")[0]
    info = J.job_set_delivery(None, J.NULL, str(st.folder), post={"speed": 1.2, "paragraph_pause_s": 1.0},
                              units={"0": {"post": {"gain_db": -6.0}, "gen": {"temperature": 0.7}}})
    t0 = info["units"][0]["takes"][0]
    assert "\\fx\\" in t0["play"] or "/fx/" in t0["play"]
    assert info["post"]["speed"] == 1.2 and info["units"][0]["gen"] == {"temperature": 0.7}
    assert [u["pause_after_s"] for u in info["units"]] == [0.32, 1.0, 0.32]
    w0 = sf.read(t0["play"], dtype="float32")[0]
    assert abs(len(w0) / (0.6 * SR) - 1 / 1.2) < 0.04 and np.max(np.abs(w0)) < 0.4 * 10 ** (-4.5 / 20)
    res = J.job_assemble(None, J.NULL, str(st.folder), master=False)
    spans = res["spans_s"]
    assert spans[2][0] - spans[1][1] == pytest.approx(1.0, abs=1e-3)            # paragraph pause
    for rel, h in raw.items():                                                  # originals untouched
        assert hashlib.sha256((st.folder / rel).read_bytes()).hexdigest() == h
    info = J.job_set_delivery(None, J.NULL, str(st.folder), post={}, units={"0": {"post": {}, "gen": {}}})
    assert all(t["play"] == t["wav"] for u in info["units"] for t in u["takes"])
    again = sf.read(J.job_assemble(None, J.NULL, str(st.folder), master=False)["native"], dtype="float32")[0]
    assert np.array_equal(again, base_audio)                                    # defaults: bit-identical
    assert "post" not in json.loads((st.folder / "takes.json").read_text(encoding="utf-8"))
    with pytest.raises(Exception):
        J.job_set_delivery(None, J.NULL, str(st.folder), post={"emotion": 1})
    with pytest.raises(J.JobError):
        J.job_set_delivery(None, J.NULL, str(st.folder), units={"1": {"gen": {"style": "happy"}}})


# ---------------- custom presets ----------------
def test_custom_presets_protect_factory_and_store_exact_values(tmp_path):
    from zerovoice.user_presets import PresetError, UserPresets
    f = tmp_path / "user_presets.json"
    up = UserPresets(f)
    factory_before = dict(up.factory)
    s = {"base": PODCAST, "voice": "owner/owner_signature", "params": {"temperature": 0.75},
         "post": {"speed": 1.05, "pitch_st": 0.0, "sentence_pause_s": 0.4}, "accent": "signature"}
    pid = up.create("Calm podcast", s)
    d = UserPresets(f).get(pid)                                                  # persisted
    assert d["params"] == {"temperature": 0.75} and d["post"] == {"speed": 1.05, "sentence_pause_s": 0.4}
    with pytest.raises(PresetError):
        up.create("calm PODCAST", s)                                             # unique names
    dup = up.duplicate(pid)
    assert up.items[dup]["name"] == "Calm podcast copy" and up.items[dup]["params"] == {"temperature": 0.75}
    fd = up.duplicate(HOOK)
    assert up.items[fd]["base"] == HOOK and up.items[fd]["params"] == {}
    up.rename(dup, "Calm 2")
    up.update(pid, {**s, "params": {"temperature": 0.8}})
    assert up.items[pid]["params"] == {"temperature": 0.8}
    for op in (lambda: up.delete(PODCAST), lambda: up.rename(HOOK, "X"),
               lambda: up.update(PODCAST, s), lambda: up.create("x", {**s, "base": "nope"}),
               lambda: up.create("y", {**s, "post": {"speed": 9}})):
        with pytest.raises((PresetError, postfx.PostError)):
            op()
    up.delete(dup)
    assert dup not in UserPresets(f).items and up.factory == factory_before
    from zerovoice.presets import FACTORY_FILE, PRESETS_FILE
    assert all("user_" not in p.read_text(encoding="utf-8") for p in (PRESETS_FILE, FACTORY_FILE) if p.is_file())              # factory file never written


# ---------------- voice profiles ----------------
def test_new_profile_requires_consent_and_keeps_originals(tmp_path):
    from zerovoice import voices as V
    rec = tmp_path / "my take.wav"
    sf.write(rec, tone(150, 8.0, 44100), 44100, subtype="PCM_16")
    short = tmp_path / "short.wav"
    sf.write(short, tone(150, 2.0, 44100), 44100)
    root = tmp_path / "voices"
    with pytest.raises(V.VoiceError):
        V.new_profile_files("sam", "studio", "Studio", [str(rec)], root=root)     # no consent yet
    with pytest.raises(V.VoiceError):
        V.write_consent("sam", "Sam", "Myself", "", root=root)
    V.write_consent("sam", "Sam", "This is my own voice", "I confirm this is my own voice.", root=root)
    with pytest.raises(V.VoiceError):
        V.new_profile_files("sam", "studio", "Studio", [str(short)], root=root)   # too short
    files = V.new_profile_files("sam", "studio", "Studio", [str(rec)], root=root)
    kept = root / "sam" / "reference" / "my take.wav"
    assert kept.read_bytes() == rec.read_bytes()                                    # original, byte for byte
    info = sf.info(files["reference_wav"])
    assert info.samplerate == 48000 and info.channels == 1 and abs(info.duration - 8.0) < 0.01
    from pathlib import Path
    Path(files["prompt_path"]).write_bytes(b"prompt")
    files["finish"](None)
    d = V.resolve("sam/studio", root=root)
    assert d["prompt_sha256"] == hashlib.sha256(b"prompt").hexdigest() and d["default"] is False
    assert [v["id"] for v in V.list_voices(root)] == ["sam/studio"]
    with pytest.raises(V.VoiceError):
        V.new_profile_files("sam", "studio", "Studio", [str(rec)], root=root)       # no overwrite
    Path(files["prompt_path"]).write_bytes(b"changed")
    with pytest.raises(V.VoiceError):
        V.resolve("sam/studio", root=root)                                          # integrity check kept


# ---------------- Voice Expert UI ----------------
def test_expert_panel_post_unit_accent_and_presets(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from zerovoice.app.panels.expert import ExpertPanel
    from zerovoice.user_presets import UserPresets
    up = UserPresets(tmp_path / "u.json")
    ex = ExpertPanel(up); qtbot.addWidget(ex)
    ex.snapshot = lambda: {"base": PODCAST, "voice": "owner/owner_signature"}
    assert ex.post() == {} and ex.params() == {} and ex.accent() == "signature"
    ex.pw["speed"].setValue(1.1); ex.pw["sentence_pause_s"].setValue(0.5)
    assert ex.psliders["speed"].value() == 110                              # slider follows
    assert ex.post() == {"speed": 1.1, "sentence_pause_s": 0.5}
    ex.pw["sentence_pause_s"].setValue(ex.pw["sentence_pause_s"].minimum())  # 'preset'
    assert ex.post() == {"speed": 1.1}
    assert not ex.b_post_apply.isEnabled()                                  # no project yet
    ex.set_project({"project": "x", "units": [{"index": 0}], "post": {}, "unit": "sentence"})
    assert ex.b_post_apply.isEnabled() and "Not yet applied" in ex.post_status.text()
    seen = []
    ex.post_apply.connect(lambda: seen.append(ex.post()))
    ex.b_post_apply.click()
    assert seen == [{"speed": 1.1}]
    ex.set_unit({"index": 2, "text": "Hello.", "post": {"pause_after_s": 0.8}, "gen": {"temperature": 0.7}})
    assert ex.unit_delivery() == {"post": {"pause_after_s": 0.8}, "gen": {"temperature": 0.7}}
    got = []
    ex.unit_apply.connect(lambda u, d: got.append((u, d)))
    ex.uw["speed"].setValue(0.9); ex.b_unit_apply.click()
    assert got == [(2, {"post": {"speed": 0.9, "pause_after_s": 0.8}, "gen": {"temperature": 0.7}})]
    assert not ex.b_accent.isEnabled()                                      # original accent: nothing to add
    ex.set_accent("us")
    assert ex.b_accent.isEnabled() and "EXPERIMENTAL" in ex.accent_note.text()
    # presets: factory entries are protected
    assert ex.preset_combo.currentData() == PODCAST
    assert not ex.pb["delete"].isEnabled() and not ex.pb["rename"].isEnabled()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Fast US", True)))
    ex.w["temperature"].setValue(0.8)
    ex.pb["save_as"].click()
    pid = ex.preset_combo.currentData()
    assert up.items[pid] == {**up.items[pid], "name": "Fast US", "params": {"temperature": 0.8},
                             "post": {"speed": 1.1}, "accent": "us", "base": PODCAST}
    assert ex.pb["delete"].isEnabled() and not ex.pb["save"].isEnabled()
    ex.reset_original()
    assert ex.post() == {} and ex.params() == {} and ex.accent() == "signature"
    assert ex.pb["save"].isEnabled()                                        # differs from the stored preset
    chosen = []
    ex.preset_selected.connect(chosen.append)
    ex.preset_combo.setCurrentIndex(ex.preset_combo.findData(pid)); ex._preset_chosen()
    assert ex.params() == {"temperature": 0.8} and ex.post() == {"speed": 1.1} and ex.accent() == "us"
    assert chosen[-1]["base"] == PODCAST
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    ex.pb["delete"].click()
    assert pid not in up.items and ex.preset_combo.findData(pid) == -1


def test_mainwindow_passes_post_and_shows_hints(qtbot, tmp_path, monkeypatch):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    from zerovoice import user_presets
    monkeypatch.setattr(user_presets, "STORE", tmp_path / "u.json")
    monkeypatch.setattr(user_presets.UserPresets.__init__, "__defaults__", (tmp_path / "u.json", None))
    s = AppSettings(tmp_path / "s.ini"); s.set("paths/projects", str(tmp_path / "p"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.script.setPlainText("WOW this is great!! no ending")
    assert "Delivery hints (" in w.hints_label.text()
    calls = []
    monkeypatch.setattr(w.gen, "generate", lambda *a, seed=None: calls.append(a) or calls.append(seed) or True)
    monkeypatch.setattr(w, "_voice_ok", lambda: True)
    w._set_presets({"styles": {PODCAST: {"name": "Signature Podcast Pro", "unit": "sentence",
                                                         "seed": 1234, "pause_s": 0.32,
                                                         "mastering": {"preset": "podcast_pro"}}}})
    monkeypatch.setattr(type(w.bridge), "ready", property(lambda self: True))
    w.expert.pw["pitch_st"].setValue(-1.0)
    w._update_generate(); w.generate()
    assert calls and calls[0][-1] == {"pitch_st": -1.0} and calls[0][-2] == {}
    assert calls[1] is None                         # no profile seed: the style's seed (Phase 6M)
    for k in ("alts", "new_voice", "test_voice", "hints"):
        assert w.a[k].text()
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def test_folding_groups_keeps_values_and_states(qtbot):
    """Owner feedback (6M-A/B): collapsible groups only hide; values, enabled states and hidden widgets are kept."""
    from zerovoice.app.panels.expert import ExpertPanel
    p = ExpertPanel(None); qtbot.addWidget(p); p.show()
    g, _ = p._folds["Voice processing"]
    p.pw["speed"].setValue(1.2)
    apply_enabled = p.b_post_apply.isEnabled()
    g.setChecked(False)
    assert not p.pw["speed"].isVisible() and g.maximumHeight() < 60 and "Voice processing" in p.folds_closed()
    g.setChecked(True)
    assert p.pw["speed"].isVisible() and p.pw["speed"].value() == 1.2 and p.b_post_apply.isEnabled() == apply_enabled
    p.set_folds({"Regeneration limits"})
    assert p.folds_closed() == {"Regeneration limits"} and p.regen["max_attempts"].value() == 3
