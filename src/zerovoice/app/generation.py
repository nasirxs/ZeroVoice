"""Generation controller: runs worker generation jobs for the current generation project (`<name>.zvproj` folder with
takes.json) and keeps the Voice track in sync with each unit's selected take.

- Streaming: every `progress` event that carries a finished take is converted to 48 kHz in the background and placed
  on the Voice track immediately, using the same layout rule as the worker's assembly (edit_ops.layout_voice).
- The whole generation is one undoable edit ("Generate"), so Undo restores the timeline as it was before.
- Take decisions and new takes change ONLY the affected sentence's clip (edit_ops.apply_unit_takes), so the user's other
  Voice-track edits survive. Each is one undo step that restores both the timeline and the decision record in
  takes.json (worker `restore_units`), so the two never disagree.
- Stop = soft cancel (stops before the next sentence). For single-pass presets, or when no `cancelled` event arrives
  within 5 s, "Stop now" becomes available: it terminates the worker tree and restarts it (ARCHITECTURE.md §2).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import soundfile as sf
from PySide6.QtCore import QObject, QThreadPool, QTimer, Signal
from PySide6.QtGui import QUndoCommand

from .. import postfx
from ..project import edit_ops as E
from ..text import paragraph_ends, split_sentences
from .editor import EditCommand

SOFT_CANCEL_GRACE_MS = 5000


def slug(text: str, n: int = 4) -> str:
    words = re.findall(r"[A-Za-z0-9]+", text)[:n]
    return ("_".join(words) or "project")[:40]


def unit_states(info: dict | None) -> list[dict]:
    """The decision record of every unit (what `restore_units` puts back)."""
    return [{"index": u["index"], "selected": u["selected"], "approved": u["approved"], "review": u.get("review"),
             "statuses": {t["id"]: t["status"] for t in u["takes"]}} for u in (info or {}).get("units") or []]



def delivery_state(info: dict | None) -> dict:
    """Voice post-processing + sentence-level delivery of a project (what `set_delivery` puts back)."""
    info = info or {}
    return {"post": dict(info.get("post") or {}),
            "units": {str(u["index"]): {"post": dict(u.get("post") or {}), "gen": dict(u.get("gen") or {}),
                                        "voice": u.get("voice")}
                      for u in info.get("units") or []}}


def play_of(t: dict) -> str:
    return t.get("play") or t["wav"]


def applied_from(info: dict | None) -> dict:
    """unit -> (selected take, audio file on the timeline)."""
    out = {}
    for u in (info or {}).get("units") or []:
        t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
        out[u["index"]] = (u["selected"], play_of(t) if t else None)
    return out


def remap_path(p: str, old: str, new: str) -> str:
    """p inside folder `old` -> the same file inside `new` (path-aware: 'A.zvproj2' is not inside 'A.zvproj')."""
    try:
        return str(Path(new) / Path(p).resolve().relative_to(Path(old).resolve()))
    except ValueError:
        return p

class TakeCommand(QUndoCommand):
    """Undo step for a take decision / new take: timeline snapshot + decision record, restored together."""
    def __init__(self, gen: "Generation", text, p_before, p_after, st_before, st_after):
        super().__init__(text)
        self.gen, self.pb, self.pa, self.sb, self.sa = gen, p_before, p_after, st_before, st_after
        self._first = True

    def redo(self):
        if self._first:          # already applied when pushed
            self._first = False
            return
        self.gen._restore(self.pa, self.sa)

    def undo(self):
        self.gen._restore(self.pb, self.sb)


class DeliveryCommand(QUndoCommand):
    """Undo step for voice post-processing / sentence delivery: timeline snapshot + settings, restored together."""
    def __init__(self, gen: "Generation", text, p_before, p_after, d_before, d_after):
        super().__init__(text)
        self.gen, self.pb, self.pa, self.db, self.da = gen, p_before, p_after, d_before, d_after
        self._first = True

    def redo(self):
        if self._first:
            self._first = False
            return
        self.gen._restore_delivery(self.pa, self.da)

    def undo(self):
        self.gen._restore_delivery(self.pb, self.db)


class Generation(QObject):
    info_changed = Signal(object)        # project_info dict (or None)
    busy_changed = Signal(bool)
    stop_now_available = Signal(bool)
    log = Signal(str)
    _take_ready = Signal(object)

    def __init__(self, bridge, editor, settings, parent=None):
        super().__init__(parent)
        self.bridge, self.editor, self.settings = bridge, editor, settings
        self.info: dict | None = None
        self.preset_meta: dict = {}          # style name -> list_presets entry
        self.job: str | None = None
        self.kind: str | None = None
        self.media: dict[str, dict] = {}     # take wav path -> {key, frames, native_len, native_sr}
        self._pending_media: set[str] = set()
        self._before = None                  # project snapshot at the start of a generation (for one undo step)
        self._streamed: dict[int, str] = {}  # unit -> wav streamed during the running job
        self.unit_kind = "sentence"
        self.pause_s = 0.0
        self._applied: dict[int, str | None] | None = None   # unit -> take shown on the timeline (None: lay out fully)
        self._full = True                    # next layout rebuilds the Voice track (new or reloaded generation)
        self._states_before: list | None = None
        self._restore_jobs: set[str] = set()
        self._grace = QTimer(self, singleShot=True, interval=SOFT_CANCEL_GRACE_MS,
                             timeout=lambda: self.stop_now_available.emit(self.busy))
        bridge.event.connect(self._on_event)
        bridge.engine_state.connect(self._engine_state)
        self._take_ready.connect(self._on_take_ready)

    @property
    def busy(self) -> bool:
        return self.job is not None

    @property
    def voice_track(self):
        return self.editor.project.tracks[0]

    # ---------- commands ----------
    def generate(self, script: str, voice: str, preset: str, params: dict | None, post: dict | None = None,
                 seed: int | None = None) -> bool:
        if self.busy or not self.bridge.ready:
            return False
        meta = self.preset_meta.get(preset, {})
        self.unit_kind, self.pause_s = meta.get("unit", "sentence"), meta.get("pause_s") or 0.0
        post = postfx.compact(post or {})
        self._stream_pauses = None
        if self.unit_kind == "sentence" and post:
            n = len(split_sentences(script))
            self._stream_pauses = dict(enumerate(postfx.unit_pauses(n, self.pause_s, post, paragraph_ends(script))))
        from . import workspace                 # 6P: untitled work lives in the private workspace until saved
        folder = workspace.new_folder(self.settings, f"{slug(script)}_{time.strftime('%Y%m%d_%H%M%S')}")
        self.info, self._applied, self._full = None, None, True
        self._last_project = str(folder)    # what to reload if the job is stopped or the engine dies
        self._start("generate", dict(project=str(folder), preset=preset, script=script, voice=voice,
                                     inspect=False, params=params or None, post=post or None, seed=seed),
                    op="project_new")
        self.log.emit(f"Generating {meta.get('name', preset)} → {folder.name}")
        return True

    def new_take(self, units: list[int], params: dict | None, count: int = 1, select: bool = False):
        if self.busy or not self.info:
            return
        self._start("new_take", dict(project=self.info["project"], units=units, params=params or None,
                                     inspect=False, count=int(count), select_new=select), op="generate_units")

    # ---------- performance profiles (Phase 6L-F) ----------
    _render_after: list | None = None

    def assign_performance(self, units: list[int], voice: str | None, render: bool = True) -> bool:
        """Give sentences a performance profile (None = the project voice): one undo step. With `render`, sentences
        whose selected take was made with another profile then get one new take with the assigned profile, which
        becomes their selected take (approved sentences are never touched). Other sentences are not changed."""
        if self.busy or not self.info or not units:
            return False
        self._render_after = list(units) if render else None
        return self.set_delivery(units={str(u): {"voice": voice} for u in units}, label="Performance Profile")

    def stale_performance(self, info: dict | None = None) -> list[int]:
        """Sentences whose selected take was made with a different profile than the one assigned (not approved)."""
        out = []
        for u in (info or self.info or {}).get("units") or []:
            t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
            if t and t.get("voice") and u.get("voice_effective") and t["voice"] != u["voice_effective"] \
                    and not u.get("approved"):
                out.append(u["index"])
        return out

    def accent_takes(self, units: list[int], accent: str):
        """EXPERIMENTAL accent alternatives: added as extra takes, never selected automatically."""
        if self.busy or not self.info or not units:
            return
        self._start("accent", dict(project=self.info["project"], units=units, accent=accent), op="accent_takes")
        self.log.emit(f"Accent alternatives ({accent.upper()}, experimental) for {len(units)} sentence(s): loading "
                      "VoiceDesign, then OpenVoice (one model at a time)…")

    def set_delivery(self, post: dict | None = None, units: dict | None = None, label: str = "Voice Processing"):
        """Apply voice post-processing and/or sentence delivery to the project (one undo step). Takes are unchanged;
        the Voice track is laid out again from the processed copies."""
        if self.busy or not self.info or "units" not in self.info:
            return False
        self._delivery_label = label
        self._start("delivery", dict(project=self.info["project"], post=post, units=units), op="set_delivery")
        return True

    def delivery(self) -> dict:
        return delivery_state(self.info)

    def edited_units(self) -> dict:
        """{unit: take id} for sentences whose clip was split or trimmed on the timeline (its "unit<i>" clip is gone
        but its audio is there): the take whose audio those pieces play."""
        out = {}
        try:
            clips = self.editor.project.track(self.voice_track.id).clips
        except Exception:
            return out
        ids = {c.id for c in clips}
        for u in (self.info or {}).get("units") or []:
            if f"unit{u['index']}" in ids:
                continue
            k2t = {self.media[w]["key"]: t["id"] for t in u["takes"] for w in {t["wav"], play_of(t)}
                   if w in self.media}
            on = [k2t[c.source] for c in clips if c.source in k2t]
            if on:
                out[u["index"]] = on[0]
        return out

    EDITED_WHY = ("it was split or trimmed on the timeline, and replacing its audio would lose those edits")

    def decide(self, action: str, unit: int, take: str | None = None):
        if self.busy or not self.info:
            return
        held = self.edited_units()
        if unit in held and ((action == "approve" and take and take != held[unit]) or
                             (action == "reject" and take == held[unit])):
            self.log.emit(f"Sentence {unit + 1}: take not changed — {self.EDITED_WHY}. Undo the edit, or delete the "
                          "sentence's pieces from the timeline and choose the take again.")
            return
        self._last_decision = (action, unit, take)
        self._start("decide", dict(project=self.info["project"], action=action, unit=unit, take=take), op="decide")

    def inspect(self, max_errors: int | None = None):
        """Inspect All: transcribe + check every take not yet inspected (worker `check`; Qwen is unloaded first).
        The worker then selects the best usable take per unit, so this is an undoable decision step."""
        if self.busy or not self.info:
            return
        self._start("inspect", dict(project=self.info["project"], max_errors=max_errors, hold=self.edited_units()),
                    op="check")
        self.log.emit("Inspecting takes (speech recognition)…")

    def regenerate(self, max_attempts: int, max_total: int, max_errors: int):
        """Regenerate Flagged within the bounds; approved units are never touched (worker rule)."""
        if self.busy or not self.info:
            return
        self._start("regenerate", dict(project=self.info["project"], max_attempts=max_attempts, max_total=max_total,
                                       max_errors=max_errors, hold=self.edited_units()), op="regenerate")
        self.log.emit(f"Regenerating flagged sentences (≤{max_attempts} rounds, ≤{max_total} takes per round)…")

    def open_project(self, folder: str, adopt: bool = True):
        """Open a project's takes. adopt=True: a saved timeline was restored, so adopt the takes WITHOUT re-laying out.
        adopt=False: a generated project without project.json — lay out the selected takes from takes.json.
        If the engine is still starting, the takes load as soon as it is ready."""
        self.info, self._applied, self._full, self._adopt = {"project": folder}, None, not adopt, adopt
        self._last_project = folder
        if self.bridge.ready:
            self.refresh()
        else:
            self.log.emit("The takes will load as soon as the engine is ready…")
            self._reloads = 0
            QTimer.singleShot(500, self._reload_after_restart)

    def adopt_folder(self, folder: str):
        """Save As copied the generation project to `folder`: continue there (same takes, same audio content)."""
        old = (self.info or {}).get("project")
        if old:
            self.media = {remap_path(w, old, folder): m for w, m in self.media.items()}
        self.info = {**(self.info or {}), "project": folder}
        self._last_project = folder
        self.refresh()

    _adopt = False

    def refresh(self):
        if self.info and not self.busy:
            self._start("info", dict(project=self.info["project"]), op="project_info")

    # ---------- auditioning ----------
    _pending_preview: tuple | None = None
    _compare_jobs: dict = {}
    compare_ready = Signal(int, object)     # unit, {take id: loudness-matched wav}

    def preview(self, tag: str, wav: str, matched: bool = False, start: int | None = None):
        m = self.media.get(wav)
        if m is None:
            self._pending_preview = (tag, wav, matched, start)
            self._prepare_media(wav)
            return
        self.editor.preview(tag, m["key"], m["frames"], keep_position=tag.endswith(":ab"), start=start)

    def request_compare(self, unit: int):
        """Loudness-matched copies of a unit's takes for fair A/B (runs alongside other jobs in the worker queue)."""
        if self.info and self.bridge.ready:
            jid = self.bridge.submit("compare", project=self.info["project"], unit=unit)
            if jid:
                self._compare_jobs = {**self._compare_jobs, jid: unit}

    def stop(self):
        if not self.busy:
            return
        self.bridge.cancel(self.job)
        self.log.emit("Stopping after the current sentence…")
        if self.unit_kind == "clip":
            self.stop_now_available.emit(True)    # a single-pass clip has no safe point
        else:
            self._grace.start()

    def stop_now(self):
        if not self.busy:
            return
        self.log.emit("Stop now: terminating the engine (finished takes are kept) and restarting it.")
        self._finish(None)
        self.bridge.hard_cancel()
        self._reloads = 0
        QTimer.singleShot(500, self._reload_after_restart)

    # ---------- internals ----------
    def _start(self, kind: str, params: dict, op: str):
        jid = self.bridge.submit(op, **params)
        if jid is None:
            self.log.emit("Engine not ready.")
            return
        self.job, self.kind = jid, kind
        if kind in ("decide", "new_take", "inspect", "regenerate", "accent"):
            self._before = self.editor.project
            self._states_before = unit_states(self.info)
        if kind == "delivery":
            self._before = self.editor.project
            self._delivery_before = delivery_state(self.info)
        if kind in ("generate", "new_take"):
            self._before = self.editor.project
            self._streamed = {}
            if kind == "generate":   # a new generation replaces the Voice track
                self._states_before = None
                old = self.editor.project
                self.editor.set_project(old.with_track(self.voice_track.with_clips([])))
                self.editor.note_cleanup_loss(old, self.editor.project, "Regeneration")
        self.busy_changed.emit(True)

    def _finish(self, info: dict | None):
        self._grace.stop()
        self.stop_now_available.emit(False)
        kind, self.job, self.kind = self.kind, None, None
        render = self._render_after if kind == "delivery" else None
        self._render_after = None
        if kind in ("generate", "delivery"):
            self._full = True            # finished or interrupted / new pauses: lay out what the project holds
        if kind == "delivery" and (info is None or self._before is None):
            self._delivery_before = None
        if kind in ("generate", "new_take", "decide", "inspect", "regenerate", "accent", "delivery") \
                and self._before is not None:
            self._undo_label = {"generate": "Generate", "new_take": "New Take", "inspect": "Inspect (best takes)",
                                "regenerate": "Regenerate Flagged", "accent": "Accent Takes",
                                "delivery": self._delivery_label}.get(kind) or self._decision_label(info)
        if info is not None and kind == "regenerate" and "still_flagged" in info:
            fixed, still = info.get("corrected") or [], info["still_flagged"]
            s = lambda us: ", ".join(str(u + 1) for u in us)                    # noqa: E731
            self.log.emit(f"Regenerate Flagged: {len(info.get('rounds') or [])} round(s); "
                          + (f"corrected and re-inspected: sentence(s) {s(fixed)}; " if fixed else "")
                          + (f"NOT corrected: sentence(s) {s(still)}" if still else "nothing left flagged"))
            from .panels.inspector import regen_text
            byu = {u["index"]: u for u in info.get("units") or []}
            for u in still:
                why = [p["text"] for p in byu.get(u, {}).get("script_problems") or []]
                self.log.emit(f"  Sentence {u + 1}: {regen_text((info.get('outcome') or {}).get(u) or (info.get('outcome') or {}).get(str(u)))}"
                              + (f" Script check: {' '.join(why)}" if why else ""))
        if info is not None:
            self.unit_kind = info.get("unit", self.unit_kind)
            self.pause_s = info.get("pause_s") or 0.0
            self.info = info
            if self._adopt and "units" in info:       # opened project: the saved timeline is the truth
                self._adopt = False
                self._applied = applied_from(info)
                for u in info["units"]:                 # 48 kHz copies (cache hits) for inspector / later swaps
                    t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
                    if t:
                        self._prepare_media(play_of(t))
            self.info_changed.emit(info)
        self._relayout()
        self.busy_changed.emit(False)
        self._maybe_push_undo()
        if render and info is not None:
            todo = [u for u in self.stale_performance(info) if u in render]
            if todo:
                QTimer.singleShot(0, lambda: self.new_take(todo, None, select=True))

    _undo_label: str | None = None
    _last_decision: tuple | None = None
    _delivery_before: dict | None = None
    _delivery_label = "Voice Processing"
    _stream_pauses: dict | None = None


    def _decision_label(self, info) -> str:
        act, unit, take = self._last_decision or ("decide", None, None)
        name = {"approve": "Approve", "reject": "Reject", "unreject": "Un-reject", "unapprove": "Unlock", "review": "Mark Reviewed", "unreview": "Remove Review"}.get(act, act)
        return f"{name} {take or ''} (sentence {unit + 1})".replace("  ", " ") if unit is not None else name

    def _maybe_push_undo(self):
        """One undo step per generation / decision, pushed once every needed take is on the timeline."""
        if self._undo_label and not self.busy and not self._pending_media and self._before is not None:
            after = self.editor.project
            if self._delivery_before is not None:        # post-processing / delivery: timeline + settings together
                d_after = delivery_state(self.info)
                if after is not self._before or d_after != self._delivery_before:
                    self.editor.undo.push(DeliveryCommand(self, self._undo_label, self._before, after,
                                                          self._delivery_before, d_after))
                self._delivery_before = None
            elif self._states_before is not None:          # decision or new take: timeline + takes.json together
                st_after = unit_states(self.info)
                if after is not self._before or st_after != self._states_before:
                    self.editor.undo.push(TakeCommand(self, self._undo_label, self._before, after,
                                                      self._states_before, st_after))
            elif after is not self._before:
                self.editor.undo.push(EditCommand(self.editor, self._undo_label, self._before, after,
                                                  self.editor.canvas.sel, self.editor.canvas.sel))
            self._before, self._undo_label, self._states_before = None, None, None

    def _restore(self, project, states: list[dict]):
        """Undo/redo of a TakeCommand: the timeline at once, the decision record via the worker."""
        self.editor.set_project(project)
        cur = applied_from(self.info)
        self._applied = {st["index"]: (st["selected"], next((play_of(t) for u in (self.info or {}).get("units") or []
                                                             if u["index"] == st["index"] for t in u["takes"]
                                                             if t["id"] == st["selected"]), None))
                         for st in states} if self.info else cur
        if not (self.info and self.bridge.ready):
            self.log.emit("Engine not ready: the take decision could not be restored in the project file.")
            return
        jid = self.bridge.submit("restore_units", project=self.info["project"], units=states)
        if jid:
            self._restore_jobs.add(jid)

    def _restore_delivery(self, project, state: dict):
        """Undo/redo of a DeliveryCommand: the timeline at once, the settings via the worker."""
        self.editor.set_project(project)
        if not (self.info and self.bridge.ready):
            self.log.emit("Engine not ready: the voice processing settings could not be restored in the project file.")
            return
        jid = self.bridge.submit("set_delivery", project=self.info["project"], post=state["post"],
                                 units=state["units"])
        if jid:
            self._restore_jobs.add(jid)

    def _engine_state(self, state: str):
        if state in ("crashed", "restarting") and self.busy:
            self.log.emit("Engine stopped during the job; finished takes are kept on disk.")
            self._finish(None)
            self._reloads = 0
            QTimer.singleShot(500, self._reload_after_restart)

    _reloads = 0

    def _reload_after_restart(self):
        if self.info is None and self._last_project:
            self.info = {"project": self._last_project}
        if self.info is None:
            return
        if self.bridge.ready:
            self.refresh()
        elif self._reloads < 240:      # up to 2 min for the (re)starting engine
            self._reloads += 1
            QTimer.singleShot(500, self._reload_after_restart)
        else:
            self.log.emit("The engine did not become ready: the takes were not loaded. Reopen the project when it is.")

    _last_project: str | None = None

    def _on_event(self, ev: dict):
        if ev.get("id") in self._restore_jobs and ev["type"] in ("result", "error", "cancelled"):
            self._restore_jobs.discard(ev["id"])
            if ev["type"] == "result":       # the timeline is already restored: only adopt the record
                self.info = ev["result"]
                self._applied = applied_from(self.info)
                for u in self.info.get("units") or []:
                    t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
                    if t:
                        self._prepare_media(play_of(t))
                self.info_changed.emit(self.info)
            else:
                self.log.emit(f"Could not restore the take decision: {ev.get('error') or 'cancelled'}")
            return
        if ev.get("id") in self._compare_jobs and ev["type"] in ("result", "error", "cancelled"):
            unit = self._compare_jobs.pop(ev["id"])
            if ev["type"] == "result":
                self.compare_ready.emit(unit, {f["take"]: f["wav"] for f in ev["result"]["files"]})
            return
        if ev.get("id") != self.job or self.job is None:
            return
        t = ev["type"]
        if t == "progress" and ev.get("wav"):
            self._streamed[ev["unit"]] = ev["wav"]
            w = Path(ev["wav"])
            self._last_project = str(w.parents[2] if w.parent.name == "fx" else w.parents[1])
            self._prepare_media(ev["wav"])
        elif t == "result":
            res = ev.get("result") or {}
            info = res if "units" in res else None
            if info:
                self._last_project = info["project"]
            self._finish(info)
        elif t in ("error", "cancelled"):
            err = ev.get("error")
            kind = self.kind
            self.log.emit(f"{kind}: {'cancelled' if t == 'cancelled' else err}")
            proj = self._last_project or (self.info or {}).get("project")
            self._before, self._undo_label, self._states_before = None, None, None   # nothing to undo
            self._finish(None)
            if kind == "info":       # the project itself can't be read (moved/deleted): stop here, never retry
                self.log.emit(f"Project not found or unreadable: {proj}")
                self.info, self._last_project, self._applied = None, None, None
                self.info_changed.emit(None)
            elif proj:               # show what was finished before the stop/error (one reload)
                self.info = self.info or {"project": proj}
                self.refresh()

    def _prepare_media(self, wav: str):
        if wav in self.media or wav in self._pending_media:
            return
        self._pending_media.add(wav)
        src = self.editor.sources

        def work():
            try:
                info = sf.info(wav)
                key = src.prepare(wav)
                self._take_ready.emit((wav, {"key": key, "frames": src.frames(key), "native_len": info.frames,
                                             "native_sr": info.samplerate}, None))
            except Exception as e:
                self._take_ready.emit((wav, None, str(e)))
        QThreadPool.globalInstance().start(work)

    def _on_take_ready(self, r):
        wav, media, err = r
        self._pending_media.discard(wav)
        if err:
            self.log.emit(f"Could not load take {Path(wav).name}: {err}")
            return
        self.media[wav] = media
        self._relayout()
        self._maybe_push_undo()
        if self._pending_preview and self._pending_preview[1] == wav:
            tag, _, matched, start = self._pending_preview
            self._pending_preview = None
            self.preview(tag, wav, matched, start)

    def selected_wavs(self) -> list[tuple[int, str, str]]:
        """(unit, take id or '', wav) per unit in order: the selected take, or what streamed in the running job."""
        out = {}
        for u in (self.info or {}).get("units") or []:
            t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
            if t:
                out[u["index"]] = (u["index"], t["id"], play_of(t))
        if self.busy and self.kind == "generate":     # streaming a new project: takes not yet in project_info
            for ui, wav in self._streamed.items():
                out.setdefault(ui, (ui, "", wav))
        return [out[k] for k in sorted(out)]

    def _item(self, ui, tid, m):
        label = f"S{ui + 1}" if self.unit_kind == "sentence" else "Clip"
        return {"unit": ui, **m, "label": f"{label} {tid}".strip()}

    def _relayout(self):
        if self.kind == "generate" or self._full or self._applied is None:
            self._relayout_full()
        else:
            self._relayout_changed()

    def _relayout_changed(self):
        """Only units whose selected take changed since the last layout; everything else on the track is untouched."""
        units = (self.info or {}).get("units") or []
        changes, missing = {}, False
        cur = applied_from(self.info)
        for u in units:
            ui, sel = u["index"], u["selected"]
            if self._applied.get(ui, None) == cur[ui]:
                continue
            t = next((t for t in u["takes"] if t["id"] == sel), None)
            if t is None:
                changes[ui] = None
                continue
            m = self.media.get(play_of(t))
            if m is None:
                self._prepare_media(play_of(t)); missing = True
                continue
            changes[ui] = self._item(ui, t["id"], m)
        if missing or not changes:
            return
        sr = next(iter(self.media.values()))["native_sr"] if self.media else 24000
        pz = self._pauses()
        pause = ({k: round(int(v * sr) * 48000 / sr) for k, v in pz.items()} if isinstance(pz, dict)
                 else round(int(pz * sr) * 48000 / sr))
        keys = {u["index"]: {self.media[w]["key"] for t in u["takes"] for w in {t["wav"], play_of(t)}
                             if w in self.media} for u in units}
        p, skipped = E.apply_unit_takes(self.editor.project, self.voice_track.id, changes, pause, keys)
        tl = self.edited_units() if skipped else {}
        for ui in changes:
            if ui in skipped:           # what is really on the timeline, so the revert below is not seen as a change
                t = next((t for t in units[ui]["takes"] if t["id"] == tl.get(ui)), None)
                self._applied[ui] = (t["id"], play_of(t)) if t else self._applied.get(ui)
            else:
                self._applied[ui] = cur[ui]
        if skipped:     # last line of defence: never leave the store describing audio that is not on the timeline
            hold = {u: t for u, t in tl.items() if u in skipped}
            for ui in skipped:
                self.log.emit(f"Sentence {ui + 1}: new take not applied — {self.EDITED_WHY}. Keeping the audio on "
                              "the timeline and its inspection result.")
            if hold:
                QTimer.singleShot(0, lambda: self._start("hold", dict(project=self.info["project"], hold=hold),
                                                         op="check") if not self.busy else None)
        if p != self.editor.project:
            old = self.editor.project
            self.editor.set_project(p)
            self.editor.note_cleanup_loss(old, p, "New takes / Final Studio Apply")

    def _relayout_full(self):
        items = []
        for ui, tid, wav in self.selected_wavs():
            m = self.media.get(wav)
            if m is None:
                self._prepare_media(wav)
                if self.busy:
                    break       # keep order: later units wait until earlier ones are ready
                continue
            items.append(self._item(ui, tid, m))
        if not self.busy and self.info and "units" in self.info and \
                len(items) == sum(1 for u in self.info["units"] if u["selected"]):
            self._full = False
            self._applied = applied_from(self.info)
        p = E.layout_voice(self.editor.project, self.voice_track.id, items, self._pauses())
        if p != self.editor.project:
            old = self.editor.project
            self.editor.set_project(p)
            self.editor.note_cleanup_loss(old, p, "Narration re-layout")
            if self.busy and len(items) == 1:
                self.editor.canvas.fit()

    def _pauses(self):
        """Pause after each unit: from the project record (Phase 6B), else the streaming plan, else the preset."""
        units = (self.info or {}).get("units")
        if units and all("pause_after_s" in u for u in units):
            pz = {u["index"]: u["pause_after_s"] for u in units}
            return self.pause_s if all(v == self.pause_s for v in pz.values()) else pz
        if self.busy and self.kind == "generate" and self._stream_pauses:
            return self._stream_pauses
        return self.pause_s

    def set_presets(self, styles: dict):
        self.preset_meta = styles

