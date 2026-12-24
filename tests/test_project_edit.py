"""M3: sample-exact edit operations, undo snapshots, mix, peaks and source cache (pure Python; envs\\app).

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_project_edit.py -q
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.project import edit_ops as E  # noqa: E402
from zerovoice.project.mix import render  # noqa: E402
from zerovoice.project.model import SR, Clip, Project, Track, empty_project  # noqa: E402
from zerovoice.project.peaks import Peaks  # noqa: E402
from zerovoice.project.sources import SourceCache  # noqa: E402

RNG = np.random.default_rng(7)
SRC = {"a": RNG.uniform(-1, 1, (48000, 2)).astype(np.float32), "b": RNG.uniform(-1, 1, (30000, 2)).astype(np.float32)}
audio = SRC.__getitem__


def mix(p):
    return render(p, 0, p.length, audio)


def proj():
    t1 = Track("Voice", (Clip("a", 0, 48000, 0), Clip("b", 1000, 21000, 60000)))
    t2 = Track("Rec", (Clip("b", 0, 30000, 10000, gain=0.5),))
    return Project((t1, t2))


def ref_track(p, tid):
    """Independent reference: per-track render as a plain array."""
    one = Project((p.track(tid),))
    return render(one, 0, max(one.length, 1), audio)


def test_model_validation_and_roundtrip():
    with pytest.raises(ValueError):
        Clip("a", 10, 10, 0)
    p = proj()
    q = Project.from_dict(p.to_dict())
    assert q == p and np.array_equal(mix(q), mix(p))


def test_render_matches_manual():
    p = proj()
    m = mix(p)
    exp = np.zeros((80000, 2), np.float32)
    exp[0:48000] += SRC["a"]
    exp[60000:80000] += SRC["b"][1000:21000]
    exp[10000:40000] += SRC["b"] * np.float32(0.5)
    assert np.array_equal(m, exp)
    assert np.array_equal(render(p, 12345, 777, audio), exp[12345:13122])   # windowed render == slice


def test_split_is_render_identical():
    p = proj()
    for t in (1, 4799, 24000, 47999, 60001, 79999):
        q = E.split(p, t)
        assert np.array_equal(mix(q), mix(p))
    q = E.split(p, 24000)
    assert len(q.tracks[0].clips) == 3 and q.tracks[0].clips[0].src_out == 24000 and q.tracks[0].clips[1].src_in == 24000


def test_delete_ripples_sample_exact():
    p = proj()
    tid = p.tracks[0].id
    q = E.delete(p, 1000, 5000, [tid])
    before, after = ref_track(p, tid), ref_track(q, tid)
    assert np.array_equal(after, np.concatenate([before[:1000], before[5000:]]))
    assert np.array_equal(ref_track(q, p.tracks[1].id), ref_track(p, p.tracks[1].id))   # other track untouched


def test_cut_paste_roundtrip_sample_exact():
    p = proj()
    tid = p.tracks[0].id
    q, cb = E.cut(p, 30000, 65000, [tid])
    assert cb.length == 35000
    r = E.paste(q, 30000, cb, [tid])
    assert np.array_equal(ref_track(r, tid), ref_track(p, tid))
    assert np.array_equal(mix(r), mix(p))


def test_copy_paste_inserts_and_ripples():
    p = proj()
    tid = p.tracks[0].id
    cb = E.copy(p, 100, 600, [tid])
    q = E.paste(p, 2000, cb, [tid])
    before, after = ref_track(p, tid), ref_track(q, tid)
    assert np.array_equal(after, np.concatenate([before[:2000], before[100:600], before[2000:]]))


def test_paste_across_tracks_and_gaps():
    p = proj()
    cb = E.copy(p, 40000, 70000)                 # spans a gap on track 1 and the end of track 2
    q = E.paste(p, 5000, cb)
    for tr in p.tracks:
        b, a = ref_track(p, tr.id), ref_track(q, tr.id)
        L = 30000
        seg = np.zeros((L, 2), np.float32)
        piece = b[40000:70000]
        seg[:len(piece)] = piece
        exp = np.concatenate([b[:5000], seg, b[5000:]])
        exp = exp[:len(a)] if len(exp) >= len(a) else np.concatenate([exp, np.zeros((len(a) - len(exp), 2), np.float32)])
        assert np.array_equal(a, exp), tr.name


def test_paste_single_track_into_other_track():
    p = proj()
    t1, t2 = p.tracks[0].id, p.tracks[1].id
    cb = E.copy(p, 0, 1000, [t1])
    q = E.paste(p, 0, cb, [t2])
    assert np.array_equal(ref_track(q, t2)[:1000], ref_track(p, t1)[:1000])
    assert np.array_equal(ref_track(q, t1), ref_track(p, t1))


def test_trim_keeps_positions():
    p = proj()
    tid = p.tracks[0].id
    q = E.trim(p, 20000, 65000, [tid])
    b, a = ref_track(p, tid), ref_track(q, tid)
    assert len(a) == 65000 and not a[:20000].any() and np.array_equal(a[20000:65000], b[20000:65000])


def test_invalid_ranges():
    p = proj()
    for a, b in ((5, 5), (10, 3), (-1, 4)):
        with pytest.raises(ValueError):
            E.delete(p, a, b)


def test_random_edit_sequence_undo_restores_identical_render():
    """Random split/cut/paste/delete/trim sequence; walking the snapshot history back restores identical renders."""
    rnd = random.Random(3)
    p = proj()
    hist, renders = [p], [mix(p)]
    cb = None
    for _ in range(60):
        L = max(p.length, 10)
        a = rnd.randrange(0, L - 1); b = rnd.randrange(a + 1, L + 1)
        tr = rnd.choice([None, [p.tracks[0].id], [p.tracks[1].id]])
        op = rnd.choice(["split", "cut", "paste", "delete", "trim", "copy"])
        if op == "split":
            p = E.split(p, a, tr)
        elif op == "cut":
            p, cb = E.cut(p, a, b, tr)
        elif op == "copy":
            cb = E.copy(p, a, b, tr)
            continue
        elif op == "paste" and cb:
            p = E.paste(p, a, cb, tr)
        elif op == "delete":
            p = E.delete(p, a, b, tr)
        elif op == "trim" and rnd.random() < 0.2:
            p = E.trim(p, a, b, tr)
        hist.append(p); renders.append(mix(p) if p.length else np.zeros((0, 2), np.float32))
        for t in p.tracks:                                   # invariants: valid spans inside the source
            for c in t.clips:
                assert 0 <= c.src_in < c.src_out <= len(SRC[c.source]) and c.position >= 0
    for snap, r in zip(reversed(hist), reversed(renders)):  # undo = restore snapshot
        assert np.array_equal(mix(snap) if snap.length else np.zeros((0, 2), np.float32), r)


def test_peaks_envelope_matches_bruteforce():
    x = SRC["a"]
    pk = Peaks(x)
    lo, hi = x.min(axis=1), x.max(axis=1)
    for s0, spp, w in ((0, 1, 50), (100, 3.5, 200), (0, 64, 100), (500, 300.0, 120), (0, 4000, 12), (47000, 50, 40)):
        mn, mx = pk.envelope(s0, spp, w)
        for i in range(w):
            a = int(s0 + i * spp); b = max(int(s0 + (i + 1) * spp), a + 1)
            if a >= len(x):
                assert mn[i] == 0 and mx[i] == 0
                continue
            b = min(b, len(x))
            blk = max((bl for bl, _, _ in pk.levels if bl <= spp), default=1)
            a2, b2 = a // blk * blk, min(-(-b // blk) * blk, len(x))   # block-aligned bounds (display granularity)
            assert lo[a2:b2].min() <= mn[i] <= lo[a:b].min() + 1e-7
            assert hi[a:b].max() - 1e-7 <= mx[i] <= hi[a2:b2].max()


def test_source_cache_exact_at_48k_and_resamples(tmp_path):
    cache = SourceCache(tmp_path / "c")
    x = (RNG.uniform(-0.5, 0.5, 9600)).astype(np.float32)
    f48 = tmp_path / "x48.wav"; sf.write(f48, x, 48000, subtype="FLOAT")
    k = cache.prepare(f48)
    a = cache.audio(k)
    assert a.shape == (9600, 2) and np.array_equal(a[:, 0], x) and np.array_equal(a[:, 1], x)
    assert cache.prepare(f48) == k                           # content-addressed, no second conversion
    f24 = tmp_path / "x24.wav"; sf.write(f24, x[:4800], 24000, subtype="PCM_24")
    k2 = cache.prepare(f24)
    assert abs(cache.frames(k2) - 9600) <= 2                  # 24 kHz -> 48 kHz length
    assert cache.path(k2).stat().st_size == cache.frames(k2) * 8      # raw stereo float32 at 48 kHz
    assert isinstance(cache.audio(k), np.memmap)                        # memory-mapped, not loaded
    orig = f24.read_bytes()
    assert f24.read_bytes() == orig and not list((tmp_path / "c").glob("*.partial.*"))


def _gen_track(lengths, pause):
    clips, pos = [], 0
    for i, n in enumerate(lengths):
        clips.append(Clip(f"k{i}", 0, n, pos, label=f"S{i + 1}", id=f"unit{i}"))
        pos += n + pause
    p = empty_project()
    return p.with_track(p.tracks[0].with_clips(clips)), p.tracks[0].id


def test_apply_unit_takes_changes_only_that_sentence():
    P = 1000
    p, tid = _gen_track([5000, 6000, 7000], P)
    # replace unit 1 with a longer take: later clips ripple by the difference, earlier ones untouched
    q, skipped = E.apply_unit_takes(p, tid, {1: {"key": "k1b", "frames": 6500, "label": "S2 b"}}, P)
    c = {x.id: x for x in q.track(tid).clips}
    assert not skipped and c["unit1"].source == "k1b" and c["unit1"].position == 6000
    assert c["unit0"] == p.track(tid).clips[0] and c["unit2"].position == 5000 + 6500 + 2 * P
    # remove unit 1 (all takes rejected): it and one pause disappear, the rest closes up
    q, _ = E.apply_unit_takes(p, tid, {1: None}, P)
    assert [x.id for x in q.track(tid).clips] == ["unit0", "unit2"] and q.track(tid).clips[1].position == 6000
    # insert it again: back to the original layout, sample-exact
    r, _ = E.apply_unit_takes(q, tid, {1: {"key": "k1", "frames": 6000, "label": "S2"}}, P)
    assert sorted(r.track(tid).clips, key=lambda x: x.position) == sorted(p.track(tid).clips, key=lambda x: x.position)
    # identical take: nothing changes
    same, _ = E.apply_unit_takes(p, tid, {0: {"key": "k0", "frames": 5000}}, P)
    assert same == p


def test_apply_unit_takes_keeps_user_edits():
    P = 1000
    p, tid = _gen_track([5000, 6000, 7000], P)
    # the user ripple-deletes 1000 samples inside unit 2, splitting it into two new clips
    edited = E.delete(p, 14000, 15000, (tid,))
    assert not any(c.id == "unit2" for c in edited.track(tid).clips)
    # a new take for unit 0 ripples the user's pieces but keeps them
    q, skipped = E.apply_unit_takes(edited, tid, {0: {"key": "k0b", "frames": 4000}}, P)
    pieces = [x for x in q.track(tid).clips if x.source == "k2"]
    assert not skipped and len(pieces) == len([x for x in edited.track(tid).clips if x.source == "k2"]) >= 2
    assert all(x.position == y.position - 1000 for x, y in zip(sorted(pieces, key=lambda c: c.position),
               sorted([x for x in edited.track(tid).clips if x.source == "k2"], key=lambda c: c.position)))
    # a new take for the split unit is not placed automatically (no duplicate audio, no guessing)
    q2, skipped = E.apply_unit_takes(edited, tid, {2: {"key": "k2b", "frames": 7000}}, P, {2: {"k2", "k2b"}})
    assert skipped == [2] and q2 == edited

