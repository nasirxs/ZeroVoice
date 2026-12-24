"""Production controller (M5): inspect a selection, master the mix, export, stems / Edit in Audacity.

- Mixes are rendered from the timeline in the thread pool (numpy) as 48 kHz / 24-bit WAV under the project's
  `renders/` folder; FFmpeg work (mastering, export) runs in the worker (ARCHITECTURE.md: the UI never blocks).
- Originals, takes and earlier masters are never overwritten: every render / master gets a new timestamped name.
- Stems are rendered per track over the full project length, so they are equal in length and sum to the mix.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QThreadPool, Signal

from ..export import check_destination
from ..project.mix import render
from ..project.model import SR, Project

AUDACITY_CANDIDATES = (r"C:\Program Files\Audacity\Audacity.exe", r"C:\Program Files (x86)\Audacity\Audacity.exe")


def find_audacity(configured: str | None = None) -> str | None:
    for c in ([configured] if configured else []) + list(AUDACITY_CANDIDATES):
        if c and Path(c).is_file():
            return c
    return shutil.which("audacity")


CHUNK = SR * 10        # render/write 10 s at a time: memory stays flat for any project length


def _write(path: Path, p, a: int, b: int, audio, subtype: str = "PCM_24") -> Path:
    """Samples [a, b) of the mix of `p` to a 48 kHz stereo WAV, chunk by chunk, written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.wav")
    with sf.SoundFile(tmp, "w", SR, 2, subtype=subtype) as f:
        for s in range(a, b, CHUNK):
            data = render(p, s, min(CHUNK, b - s), audio)
            f.write(data if subtype == "FLOAT" else np.clip(data, -1.0, 1.0, out=data))
    os.replace(tmp, path)
    return path


def write_mix(p, audio, a: int, b: int, path: Path) -> Path:
    """Samples [a, b) of the timeline mix as a 48 kHz / 24-bit stereo WAV."""
    return _write(path, p, a, b, audio)


def voice_labels(p) -> list[tuple[float, float, str]]:
    """Audacity labels (start s, end s, text) for the clips of the Voice track (first track), in time order."""
    return [(c.position / SR, c.end / SR, c.label or c.id) for c in sorted(p.tracks[0].clips, key=lambda c: c.position)]


def stem_paths(p, folder: Path, name: str) -> list[Path]:
    out = []
    for i, tr in enumerate(p.tracks):
        if tr.clips:
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tr.name) or f"track{i + 1}"
            out.append(folder / f"{name}_{i + 1:02d}_{safe}.wav")
    return out


def stems_targets(p, folder: Path, name: str, labels: bool = True) -> list[Path]:
    return stem_paths(p, folder, name) + ([folder / "labels.txt"] if labels else []) + [folder / f"{name}.lof"]


def export_stems(p, audio, folder: Path, name: str, subtype: str = "PCM_24", labels: bool = True,
                 overwrite: bool = False) -> dict:
    """One WAV per non-empty track (full project length), labels.txt for the Voice track and an Audacity .lof.
    Refuses protected folders, and existing files unless replacing them was confirmed."""
    for t in stems_targets(p, folder, name, labels):
        check_destination(t, overwrite)
    folder.mkdir(parents=True, exist_ok=True)
    n = p.length
    files = []
    for tr, f in zip([t for t in p.tracks if t.clips], stem_paths(p, folder, name)):
        one = Project(tracks=(tr,), sources=p.sources, sample_rate=p.sample_rate)
        _write(f, one, 0, n, audio, subtype)       # full project length: render() pads with silence
        files.append(f)
    out = {"folder": str(folder), "stems": [str(f) for f in files], "frames": n}
    if labels:
        lab = folder / "labels.txt"
        lab.write_text("".join(f"{a:.6f}\t{b:.6f}\t{t}\n" for a, b, t in voice_labels(p)), encoding="utf-8")
        out["labels"] = str(lab)
    lof = folder / f"{name}.lof"
    lof.write_text("".join(f'file "{f}"\n' for f in files), encoding="utf-8")
    out["lof"] = str(lof)
    return out


class Production(QObject):
    log = Signal(str)
    busy_changed = Signal(bool)
    mastered = Signal(object)            # mastering report (+ "output")
    exported = Signal(object)            # export result (probe info)
    stems_done = Signal(object)
    measured = Signal(dict)                 # Final Voice Studio readout (job_measure)
    selection_inspected = Signal(object)  # {"start": samples, "result": inspect_file result}
    _rendered = Signal(object)

    def __init__(self, bridge, editor, gen, settings, parent=None):
        super().__init__(parent)
        self.bridge, self.editor, self.gen, self.settings = bridge, editor, gen, settings
        self.jobs: dict[str, tuple] = {}      # worker job id -> (kind, context)
        self.master_info: dict | None = None  # {"output", "report", "project"} of the latest master
        self._pending = 0
        self._rendered.connect(self._on_rendered)
        bridge.event.connect(self._on_event)

    # ---------- state ----------
    @property
    def busy(self) -> bool:
        return self._pending > 0

    def _inc(self, d):
        was = self.busy
        self._pending += d
        if was != self.busy:
            self.busy_changed.emit(self.busy)

    folder_fn = None     # callable -> current project folder (set by the main window)

    def renders_dir(self) -> Path:
        f = self.folder_fn() if self.folder_fn else None
        if f is not None:
            return Path(f) / "renders"
        if self.gen.info and self.gen.info.get("project"):
            return Path(self.gen.info["project"]) / "renders"
        return Path(self.settings.get("paths/projects")) / "Untitled.renders"

    def old_renders(self) -> list[Path]:
        """Render files (mixes, old masters, selection renders) except the current master and its report."""
        d = self.renders_dir()
        keep = set()
        if self.master_info:
            o = Path(self.master_info["output"]); keep = {o, o.with_suffix(".json")}
        return [f for f in d.rglob("*") if f.is_file() and f not in keep] if d.is_dir() else []

    def master_current(self) -> bool:
        """The latest master was made from exactly the timeline as it is now."""
        return bool(self.master_info) and self.master_info["project"] == self.editor.project

    # ---------- background rendering ----------
    def _render(self, kind, ctx, fn):
        self._inc(+1)

        def work():
            try:
                self._rendered.emit((kind, ctx, fn(), None))
            except Exception as e:      # reported in the Log, never a crash
                self._rendered.emit((kind, ctx, None, str(e) or type(e).__name__))
        QThreadPool.globalInstance().start(work)

    def _on_rendered(self, r):
        kind, ctx, res, err = r
        self._inc(-1)
        if err:
            self.log.emit(f"{kind}: {err}")
            return
        if kind == "master":
            self._submit("master", ctx, src=str(res), dst=str(ctx["dst"]), preset=ctx["preset"], channels=ctx["channels"],
                         volume_db=ctx.get("volume_db", 0.0))
        elif kind == "measure":
            self._submit("measure", ctx, src=str(res), project=ctx.get("project_path"))
        elif kind == "export":
            self._submit("export", ctx, src=str(res), dst=ctx["dst"], format=ctx["format"],
                         sample_rate=ctx["sample_rate"], channels=ctx["channels"], title=ctx.get("title") or None,
                         artist=ctx.get("artist") or None, overwrite=bool(ctx.get("overwrite")),
                         codec=ctx.get("codec") or None)
        elif kind == "inspect_sel":
            self._submit("inspect_file", ctx, audio=str(res), text=ctx["text"], out_dir=str(res.parent / "reports"))
        elif kind == "stems":
            self.log.emit(f"Stems: {len(res['stems'])} files → {res['folder']}")
            if ctx.get("open_audacity"):
                exe = find_audacity(self.settings.get("paths/audacity"))
                if exe:
                    subprocess.Popen([exe, res["lof"]], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
                    self.log.emit("Opened the stems in Audacity.")
                else:
                    self.log.emit("Audacity was not found; the stems and labels are ready in the folder.")
            self.stems_done.emit(res)

    def _submit(self, op, ctx, **params):
        jid = self.bridge.submit(op, **params) if self.bridge.ready else None
        if jid is None:
            self.log.emit(f"{op}: engine not ready.")
            return
        self.jobs[jid] = (op, ctx)
        self._inc(+1)

    def _on_event(self, ev):
        if ev.get("id") not in self.jobs or ev["type"] not in ("result", "error", "cancelled"):
            return
        op, ctx = self.jobs.pop(ev["id"])
        self._inc(-1)
        if ev["type"] != "result":
            self.log.emit(f"{op}: {ev.get('error') or 'cancelled'}")
            return
        res = ev["result"]
        if op == "master":
            self.master_info = {"output": res["output"], "report": res, "project": ctx["project"]}
            a = res["after"]
            self.log.emit(f"Mastered ({res['preset']}, {res['channels']}): {a['integrated']:.1f} LUFS, "
                          f"true peak {a['true_peak']:.1f} dBTP → {Path(res['output']).name}")
            self.mastered.emit(res)
        elif op == "export":
            self.log.emit(f"Exported {Path(res['output']).name}: {res['codec']}, {res['sample_rate']} Hz, "
                          f"{res['channels']} ch, {res['duration']:.2f} s")
            self.exported.emit({**res, "range": ctx.get("range"), "source": ctx.get("source"),
                                "project": ctx.get("project"), "metadata": ctx.get("metadata_opts")})
        elif op == "measure":
            self.measured.emit(res)
        elif op == "inspect_file":
            self.selection_inspected.emit({"start": ctx["start"], "result": res})

    # ---------- commands ----------
    def master(self, preset: str, channels: str):
        ed = self.editor
        if not ed.project.length:
            self.log.emit("Nothing to master: the timeline is empty.")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = self.renders_dir()
        ctx = {"preset": preset, "channels": channels, "project": ed.project,
               "dst": d / f"master_{preset}_{channels}_{stamp}.wav",
               "volume_db": float(((self.gen.info or {}).get("post") or {}).get("gain_db") or 0.0)}
        p, audio = ed.project, ed.sources.audio
        self.log.emit(f"Mastering the timeline mix with {preset} ({channels})…")
        self._render("master", ctx, lambda: write_mix(p, audio, 0, p.length, d / f"mix_{stamp}.wav"))

    def measure(self):
        """Final Voice Studio readout: render the timeline mix (exactly what playback/export use) and measure it."""
        ed = self.editor
        if not ed.project.length:
            return
        p, audio, d = ed.project, ed.sources.audio, self.renders_dir()
        ctx = {"project_path": (self.gen.info or {}).get("project")}
        self._render("measure", ctx, lambda: write_mix(p, audio, 0, p.length, d / "studio_measure.wav"))

    def export(self, opts: dict):
        """opts: format, sample_rate, channels (1/2), source mastered|mix, range (a, b) samples, dst, title, artist."""
        ed = self.editor
        a, b = opts["range"]
        try:
            check_destination(opts["dst"], bool(opts.get("overwrite")))
        except Exception as e:
            self.log.emit(f"Export: {e}")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = self.renders_dir()
        ctx = dict(opts, project=ed.project)        # 6J-A: metadata describes exactly this timeline
        if opts["source"] == "mastered":
            if not self.master_current():
                self.log.emit("Export: the master is missing or older than the timeline; master again first.")
                return
            src = Path(self.master_info["output"])
            if (a, b) == (0, ed.project.length):
                self._submit("export", ctx, src=str(src), dst=opts["dst"], format=opts["format"],
                             sample_rate=opts["sample_rate"], channels=opts["channels"],
                             title=opts.get("title") or None, artist=opts.get("artist") or None,
                             overwrite=bool(opts.get("overwrite")), codec=opts.get("codec") or None)
                return

            def cut():     # selection of the master (same 48 kHz timeline)
                data, sr = sf.read(src, dtype="float32", always_2d=True, start=a, stop=b)
                out = d / f"master_sel_{stamp}.wav"
                sf.write(out, data, sr, subtype="PCM_24")
                return out
            self._render("export", ctx, cut)
        else:
            p, audio = ed.project, ed.sources.audio
            self._render("export", ctx, lambda: write_mix(p, audio, a, b, d / f"mix_{stamp}.wav"))

    def stems(self, folder: Path, name: str, subtype: str, labels: bool, open_audacity: bool,
              overwrite: bool = False):
        p, audio = self.editor.project, self.editor.sources.audio
        if not p.length:
            self.log.emit("Nothing to export: the timeline is empty.")
            return
        self._render("stems", {"open_audacity": open_audacity},
                     lambda: export_stems(p, audio, folder, name, subtype, labels, overwrite))

    def inspect_selection(self, a: int, b: int, text: str):
        p, audio = self.editor.project, self.editor.sources.audio
        d = self.renders_dir() / "inspect"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log.emit(f"Inspecting the selection ({(b - a) / SR:.1f} s)…")
        self._render("inspect_sel", {"start": a, "text": text},
                     lambda: write_mix(p, audio, a, b, d / f"selection_{stamp}.wav"))
