"""Job implementations shared by the engine worker (worker/server.py) and the zv_inspect CLI.

Refactored from scripts/zv_inspect.py (Phase 3D) without behaviour changes. What's added:
- EngineManager keeps Qwen loaded between jobs (persistent worker) and unloads it before Whisper runs, so only one
  large model is resident at a time.
- Context carries progress reporting and cooperative cancellation. Cancellation is checked between sentences and
  while Whisper runs; takes already written are kept.
- Voices are resolved through zerovoice.voices, which refuses voices without consent or with a changed prompt.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable

from ..inspector.report import INSPECTOR_VERSION, inspect as inspect_text, write as write_report
from ..inspector.takes import TakeStore
from ..presets import get_preset, load_style_presets, sentence_seed, unit_of
from .. import postfx
from ..text import paragraph_ends, script_problems, split_sentences
from ..voices import DEFAULT_VOICE, list_voices, resolve

ROOT = Path(__file__).resolve().parents[3]
from zerovoice.paths import env_python  # noqa: E402
WHISPER_PY = env_python("whisper")
TRANSCRIBE_SCRIPT = ROOT / "scripts" / "zv_transcribe.py"
GEN_PARAM_NAMES = ("do_sample", "top_k", "top_p", "temperature", "repetition_penalty", "subtalker_dosample",
                   "subtalker_top_k", "subtalker_top_p", "subtalker_temperature", "max_new_tokens")


class Cancelled(Exception):
    pass


def atomic_write_wav(path: Path, wav, sr: int, subtype: str = "FLOAT"):
    """Write <name>.partial.wav, then rename in one step: a kill mid-write never leaves a truncated file under the real name."""
    import soundfile as sf
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    sf.write(tmp, wav, sr, subtype=subtype)
    os.replace(tmp, path)


def clean_partials(folder: Path) -> int:
    """Remove leftovers of interrupted writes (never referenced by takes.json)."""
    n = 0
    for p in Path(folder).rglob("*.partial.*"):
        try:
            p.unlink(); n += 1
        except OSError:
            pass
    return n


class JobError(Exception):
    pass


class Context:
    """Progress sink + cancellation flag for one job."""

    def __init__(self, emit: Callable[[dict], None] | None = None, is_cancelled: Callable[[], bool] | None = None):
        self._emit = emit or (lambda ev: None)
        self._cancelled = is_cancelled or (lambda: False)

    def progress(self, stage: str, done: int | None = None, total: int | None = None, **info):
        self._emit({"stage": stage, "done": done, "total": total, **info})

    def check_cancel(self):
        if self._cancelled():
            raise Cancelled()

    @property
    def cancelled(self) -> bool:
        return self._cancelled()


NULL = Context()


class EngineManager:
    """Owns the Qwen engine for the worker's lifetime: lazy load, voice-prompt cache, explicit and idle unload."""

    def __init__(self, on_state: Callable[[str], None] | None = None):
        self.eng = None
        self.prompts: dict[str, object] = {}
        self.on_state = on_state or (lambda s: None)
        self.last_used = time.monotonic()
        self.mode = "stock" if os.environ.get("ZV_ENGINE_STOCK") == "1" else "fast"
        self.load_seconds = None

    @property
    def loaded(self) -> bool:
        return self.eng is not None

    def engine(self):
        if self.eng is None:
            self.on_state("loading")
            from ..engines.qwen3tts import Qwen3TTSEngine
            eng = Qwen3TTSEngine()
            t0 = time.perf_counter()
            eng.load()
            self.load_seconds = round(time.perf_counter() - t0, 2)
            self.eng, self.mode = eng, ("fast" if eng.fast_active else "stock")
            self.on_state("loaded")
        self.last_used = time.monotonic()
        return self.eng

    def prompt(self, voice_id: str):
        if voice_id not in self.prompts:
            v = resolve(voice_id)
            self.prompts[voice_id], _ = self.engine().load_prompt(v["prompt_path"])
        self.last_used = time.monotonic()
        return self.prompts[voice_id]

    def unload(self):
        if self.eng is None:
            return
        self.on_state("unloading")
        self.prompts.clear()  # prompt tensors live on the GPU too
        self.eng.unload()
        self.eng = None
        gc.collect()
        self.on_state("idle")

    def vram(self) -> dict:
        try:
            import torch
            if torch.cuda.is_available():
                return {"vram_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
                        "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2)}
        except Exception:
            pass
        return {}


# ---------------- ASR ----------------
def transcribe(files: list[Path], out_dir: Path, ctx: Context = NULL, args: tuple = ()) -> list[dict]:
    """Faster Whisper in its own env/process (loads once per batch, exits -> VRAM released). Cancellable.
    args: extra CLI options (6Q); with --progress, the measured position is reported as progress events."""
    if not files:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "asr.log"
    with log.open("w", encoding="utf-8") as lf:
        p = subprocess.Popen([str(WHISPER_PY), "-I", str(TRANSCRIBE_SCRIPT), *map(str, files), "--out-dir", str(out_dir),
                              *map(str, args)],
                             stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        seen = 0
        while p.poll() is None:
            if ctx.cancelled:
                p.kill(); p.wait()
                raise Cancelled()
            time.sleep(0.2)
            seen = _report(log, seen, ctx)
        _report(log, seen, ctx)
    if p.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        raise JobError(f"Transcription failed (exit {p.returncode}): {tail[-1] if tail else ''}")
    return [json.loads((out_dir / (Path(f).name + ".asr.json")).read_text(encoding="utf-8")) for f in files]


def _report(log: Path, seen: int, ctx: Context) -> int:
    """Forward new "[load]" / "[progress] <end_s> <duration_s>" lines of the Whisper log as progress events."""
    try:
        with log.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(seen); new = f.read()
    except OSError:
        return seen
    done = new.rfind("\n") + 1                       # only complete lines
    for line in new[:done].splitlines():
        if line.startswith("[progress] "):
            try:
                e, d = map(float, line.split()[1:3])
            except ValueError:
                continue
            ctx.progress("transcribe", round(min(e, d), 2), round(d, 2))
        elif line.startswith("[load] "):
            ctx.progress("transcribe", None, None, loaded=line[7:])
    return seen + len(new[:done].encode("utf-8"))


def job_transcribe(mgr, ctx, audio: str, out_dir: str, language: str | None = "auto", task: str = "transcribe",
                   words: bool = True, vad: bool = False, beam: int = 5, device: str = "auto", **_):
    """6Q Speech-to-Text: the inspector's Faster Whisper process with the studio's settings (frees the TTS model
    first: one large model on the GPU at a time)."""
    mgr.unload()
    args = ["--language", language or "auto", "--task", task, "--beam", int(beam), "--device", device, "--progress"]
    args += ([] if words else ["--no-words"]) + (["--vad"] if vad else [])
    return transcribe([Path(audio)], Path(out_dir), ctx, tuple(args))[0]


def summarize(rep: dict, report_rel: str, audio: Path | None = None) -> dict:
    o = rep["overall"]
    det = [f"{e['kind']} '{e['expected'] or ''}'->'{e['heard'] or ''}'" for s in rep["sentences"] for e in s["errors"]]
    low = sum(len(s["low_confidence"]) for s in rep["sentences"])
    return {"errors": o["errors"], "wer": o["wer"], "low_confidence": low, "detail": "; ".join(det)[:300],
            "kinds": {k: o.get(k, 0) for k in ("substitution", "missing", "unexpected", "repeated")},
            "notes": o.get("homophone", 0) + o.get("formatting", 0),
            "flagged_sentences": rep["sentences_flagged"], "report": report_rel, "version": INSPECTOR_VERSION,
            "audio_sig": audio_sig(audio) if audio else None}


def audio_sig(path: Path) -> str | None:
    """Size + modification time of the audio that was inspected (takes are never rewritten, so a change means the
    result no longer describes the file)."""
    try:
        st = Path(path).stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return None


def score_take(store: TakeStore, ui: int, t: dict, asr: dict) -> dict:
    """Inspect one take from its ASR transcript, write its report, store the summary. Returns the report."""
    text = store.units[ui]["text"] if store.data["unit"] == "sentence" else store.data["script"]
    rep = inspect_text(text, asr)
    j, _ = write_report(rep, store.folder / "reports" / Path(t["wav"]).stem, f"{store.data['preset']} {t['id']}")
    store.set_inspection(ui, t["id"], summarize(rep, str(j.relative_to(store.folder)), store.folder / t["wav"]))
    return rep


def refresh_inspections(store: TakeStore) -> dict:
    """Invalidate inspection results that no longer describe the take (Phase 6I-A):
    - made by an older inspector: re-scored from the saved transcript (CPU, no model), else cleared;
    - the take file changed since it was inspected: cleared (Inspect All checks it again).
    Never changes which take is selected. Returns {"rescored": n, "cleared": n}."""
    res = {"rescored": 0, "cleared": 0}
    for u in store.units:
        for t in u["takes"]:
            ins = t.get("inspection")
            if not ins:
                continue
            wav = store.folder / t["wav"]
            sig = ins.get("audio_sig")
            if sig is not None and sig != audio_sig(wav):
                t["inspection"] = None; res["cleared"] += 1
                continue
            if ins.get("version", 1) >= INSPECTOR_VERSION:
                continue
            asr = store.folder / "asr" / (Path(t["wav"]).name + ".asr.json")
            try:
                score_take(store, u["index"], t, json.loads(asr.read_text(encoding="utf-8")))
                res["rescored"] += 1
            except (OSError, ValueError, KeyError):
                t["inspection"] = None; res["cleared"] += 1
    if res["rescored"] or res["cleared"]:
        store.save()
    return res


# ---------------- catalogue ----------------
def job_list_voices(mgr, ctx, **_):
    return {"voices": list_voices()}


def job_list_presets(mgr, ctx, **_):
    from ..mastering import load_presets
    styles = {k: {"name": v.get("name", k), "unit": unit_of(v), "seed": v["generation"]["seed"],
                  "pause_s": v["generation"].get("sentence_pause_s"), "mastering": v.get("mastering")}
              for k, v in load_style_presets().items()}
    return {"styles": styles, "mastering": sorted(load_presets())}


def job_load(mgr, ctx, voice: str | None = None, **_):
    ctx.progress("load")
    mgr.engine()
    if voice:
        mgr.prompt(voice)
    return {"mode": mgr.mode, "load_seconds": mgr.load_seconds, **mgr.vram()}


def job_unload(mgr, ctx, **_):
    mgr.unload()
    return {"engine": "idle", **mgr.vram()}


# ---------------- post-processing (Phase 6B, non-destructive) ----------------
def unit_audio(store: TakeStore, u: int) -> dict:
    return postfx.effective_audio(store.data.get("post") or {}, store.units[u].get("post"))


def fx_rel(t: dict, audio: dict) -> str:
    return f"takes/fx/{Path(t['wav']).stem}.{postfx.settings_key(audio)}.wav"


def play_rel(store: TakeStore, u: int, t: dict) -> str:
    """The audio the timeline uses for a take: the original, or its processed copy when post-processing is set."""
    a = unit_audio(store, u)
    return t["wav"] if postfx.is_identity(a) else fx_rel(t, a)


def process_take(store: TakeStore, u: int, t: dict) -> str:
    import soundfile as sf
    rel = play_rel(store, u, t)
    if rel != t["wav"] and not (store.folder / rel).is_file():
        w, sr = sf.read(store.folder / t["wav"], dtype="float32")       # the original is only read
        (store.folder / "takes" / "fx").mkdir(parents=True, exist_ok=True)
        atomic_write_wav(store.folder / rel, postfx.process(w, sr, unit_audio(store, u)), sr)
    return rel


def ensure_processed(store: TakeStore, ctx: Context = NULL) -> int:
    todo = [(u["index"], t) for u in store.units for t in u["takes"]
            if play_rel(store, u["index"], t) != t["wav"] and not (store.folder / play_rel(store, u["index"], t)).is_file()]
    for k, (ui, t) in enumerate(todo):
        ctx.check_cancel()
        ctx.progress("process", k, len(todo), unit=ui)
        process_take(store, ui, t)
    return len(todo)


def pauses(store: TakeStore) -> list[float]:
    if store.data["unit"] != "sentence":
        return [0.0] * len(store.units)
    return postfx.unit_pauses(len(store.units), store.data.get("pause_s"), store.data.get("post") or {},
                              paragraph_ends(store.data["script"]),
                              {u["index"]: u.get("post") or {} for u in store.units}, unit_voices(store))


def unit_voice(store: TakeStore, u: int) -> str:
    """Performance profile of sentence u: its own assignment (Phase 6L-F), else the project voice."""
    return store.units[u].get("voice") or store.data.get("voice", DEFAULT_VOICE)


def unit_voices(store: TakeStore) -> list[str]:
    return [unit_voice(store, u["index"]) for u in store.units]


# ---------------- generation ----------------
def _clean_params(params: dict | None) -> dict:
    params = {k: v for k, v in (params or {}).items() if v is not None}
    bad = set(params) - set(GEN_PARAM_NAMES)
    if bad:
        raise JobError(f"Unsupported generation setting(s): {sorted(bad)}")
    return params


def generate(store: TakeStore, plan: list[dict], mgr: EngineManager, ctx: Context = NULL, params: dict | None = None):
    """Render planned takes, each with its sentence's performance profile (default: the project's voice). The engine
    stays loaded (worker) unless the caller unloads."""
    from ..presets import render_sentence
    params = _clean_params(params)
    for v in {unit_voice(store, p["unit"]) for p in plan}:
        resolve(v)  # consent + prompt integrity of every profile before any GPU work
    (store.folder / "takes").mkdir(exist_ok=True)
    clean_partials(store.folder)
    if not plan:
        return []
    eng = mgr.engine()
    referenced = {t["wav"] for u in store.units for t in u["takes"]}
    made = []
    for k, p in enumerate(plan):
        ctx.check_cancel()
        ctx.progress("generate", k, len(plan), unit=p["unit"], attempt=p["attempt"])
        t0 = time.perf_counter()
        up = {**params, **_clean_params(store.units[p["unit"]].get("gen"))}     # sentence-level delivery
        voice = unit_voice(store, p["unit"])
        w, sr = render_sentence(eng, mgr.prompt(voice), p["text"], p["seed"], trim=store.data["unit"] == "sentence",
                                **up)
        dt = time.perf_counter() - t0
        rel = f"takes/u{p['unit']:02d}_a{p['attempt']}.wav"
        if rel in referenced or store.locked(p["unit"]):
            raise JobError(f"Refusing to overwrite existing take {rel}.")
        atomic_write_wav(store.folder / rel, w, sr)
        t = store.add_take(p["unit"], rel, p["seed"], p["attempt"], voice=voice)
        if up:
            t["params"] = up
        store.save()
        made.append(t["id"])
        play = process_take(store, p["unit"], t)
        ctx.progress("generate", k + 1, len(plan), unit=p["unit"], take=t["id"], audio_s=round(len(w) / sr, 2),
                     gen_s=round(dt, 2), wav=str(store.folder / play))
        mgr.last_used = time.monotonic()
    return made


def check(store: TakeStore, mgr: EngineManager, ctx: Context = NULL, hold: dict | None = None) -> dict:
    """Transcribe + inspect takes without (current) results. Qwen is unloaded first (one large model at a time)."""
    refresh_inspections(store)
    todo = [(u["index"], t) for u in store.units for t in u["takes"] if t["inspection"] is None]
    if todo:
        ctx.check_cancel()
        mgr.unload()
        ctx.progress("inspect", 0, len(todo))
        results = transcribe([store.folder / t["wav"] for _, t in todo], store.folder / "asr", ctx)
        for k, ((ui, t), asr) in enumerate(zip(todo, results)):
            rep = score_take(store, ui, t, asr)
            ctx.progress("inspect", k + 1, len(todo), unit=ui, take=t["id"], errors=rep["overall"]["errors"])
    hold = {int(k): v for k, v in (hold or {}).items()}
    store.auto_select(hold=hold)
    store.apply_hold(hold)
    store.save()
    return {"checked": len(todo), "flagged": store.flagged()}


def job_project_new(mgr, ctx, project: str, preset: str, script: str, voice: str = DEFAULT_VOICE,
                    inspect: bool = True, params: dict | None = None, post: dict | None = None, seed: int | None = None,
                    **_):
    resolve(voice)
    post = postfx.compact(post or {})
    pr = get_preset(preset)
    script = script.strip()
    if not script:
        raise JobError("Script is empty.")
    unit = unit_of(pr)
    units = split_sentences(script) if unit == "sentence" else [script]
    store = TakeStore.create(Path(project), preset, pr, units, unit, script)
    store.data["voice"] = voice
    if seed is not None:                    # a profile's own seed (Phase 6M); default = the style's seed
        store.data["base_seed"] = int(seed)
    if post:
        store.data["post"] = post
    store.save()
    plan = [{"unit": i, "attempt": 0, "seed": store.data["base_seed"] + (i if unit == "sentence" else 0), "text": t}
            for i, t in enumerate(units)]
    generate(store, plan, mgr, ctx, params)
    if inspect:
        check(store, mgr, ctx)
    return project_info(store)


def job_generate_units(mgr, ctx, project: str, units: list[int], params: dict | None = None, inspect: bool = True,
                       count: int = 1, select_new: bool = False, **_):
    """`count` new takes (alternatives) per listed unit; approved (locked) units are skipped, never touched.
    select_new: the new take becomes the sentence's selected take (performance profile change, Phase 6L-F)."""
    store = TakeStore.open(Path(project))
    if not 1 <= int(count) <= 10:
        raise JobError("Alternatives per sentence must be 1-10.")
    plan, skipped = [], []
    for u in units:
        if store.locked(u):
            skipped.append(u)
            continue
        unit = store.units[u]
        idx = u if store.data["unit"] == "sentence" else 0
        first = max((t["attempt"] for t in unit["takes"]), default=-1) + 1
        for nxt in range(first, first + int(count)):
            plan.append({"unit": u, "attempt": nxt, "seed": sentence_seed(store.data["base_seed"], idx, nxt),
                         "text": unit["text"]})
    made = generate(store, plan, mgr, ctx, params)
    if select_new:
        for u in store.units:
            new = [t["id"] for t in u["takes"] if t["id"] in made]
            if new and not store.locked(u["index"]):
                u["selected"] = new[-1]
        store.save()
    if inspect:
        check(store, mgr, ctx)
    return {"made": made, "skipped_locked": skipped, **project_info(store)}


def job_set_delivery(mgr, ctx, project: str, post: dict | None = None, units: dict | None = None, **_):
    """Store voice post-processing (project-wide `post`) and/or sentence-level delivery (`units`:
    {index: {"post": {...} | None, "gen": {...} | None, "voice": profile id | None}}), then build the processed copies.
    Takes are never changed; a new performance profile applies to the sentence's next takes."""
    store = TakeStore.open(Path(project))
    if post is not None:
        c = postfx.compact(post)
        if c:
            store.data["post"] = c
        else:
            store.data.pop("post", None)
    for idx, d in (units or {}).items():
        u = store.units[int(idx)]
        if "voice" in d:
            v = d["voice"] or None
            if v and v != store.data.get("voice", DEFAULT_VOICE):
                resolve(v)                       # consent + prompt integrity
                u["voice"] = v
            else:
                u.pop("voice", None)             # same as the project voice: no override stored
        for key, norm in (("post", postfx.normalize_unit), ("gen", _clean_params)):
            if key in d:
                v = norm(d[key]) if d[key] else {}
                if v:
                    u[key] = v
                else:
                    u.pop(key, None)
    store.save()
    ensure_processed(store, ctx)
    return project_info(store)


def job_accent_takes(mgr, ctx, project: str, units: list[int], accent: str, **_):
    """EXPERIMENTAL: add one accent take per listed unit (accent.py). Added only; never selected or replacing."""
    import soundfile as sf
    from .. import accent as acc
    if accent not in acc.ACCENTS or accent == acc.ORIGINAL:
        raise JobError(f"Unknown accent '{accent}'.")
    ok, why = acc.available()
    if not ok:
        raise JobError(f"Accent alternatives unavailable: {why}")
    store = TakeStore.open(Path(project))
    voice = resolve(store.data.get("voice", DEFAULT_VOICE))
    style = get_preset(store.data["preset"]).get("style", "podcast")
    plan = []
    for u in units:
        if store.locked(u):
            continue
        unit = store.units[u]
        n = 1 + sum(1 for t in unit["takes"] if t.get("accent") == accent)
        idx = u if store.data["unit"] == "sentence" else 0
        plan.append({"unit": u, "n": n, "text": unit["text"],
                     "seed": store.data["base_seed"] + idx + acc.SEED_STRIDE * n})
    if not plan:
        return {"made": [], **project_info(store)}
    mgr.unload()                                  # one large model at a time
    work = store.folder / "takes" / "accent_src"
    work.mkdir(parents=True, exist_ok=True)
    designed = acc.design(plan, accent, style, on_item=lambda k: ctx.progress("accent_design", k + 1, len(plan)),
                          cancelled=lambda: ctx.cancelled)
    ctx.check_cancel()
    srcs = []
    for p_, w in zip(plan, designed):
        f = work / f"u{p_['unit']:02d}_{accent}{p_['n']}.designed.wav"
        atomic_write_wav(f, w, acc.OUT_SR)
        srcs.append(f)
    converted = acc.convert(srcs, voice, on_item=lambda k: ctx.progress("accent_convert", k + 1, len(plan)),
                            cancelled=lambda: ctx.cancelled)
    made = []
    for p_, w in zip(plan, converted):
        tid = f"u{p_['unit']:02d}_{accent}{p_['n']}"
        rel = f"takes/{tid}.wav"
        if (store.folder / rel).exists():
            raise JobError(f"Refusing to overwrite existing take {rel}.")
        atomic_write_wav(store.folder / rel, w, acc.OUT_SR)
        t = store.add_take(p_["unit"], rel, p_["seed"], -1, take_id=tid, select=False, accent=accent,
                           experimental=True, pipeline="VoiceDesign → OpenVoice V2 (tau 0.3, watermarked)")
        store.save()
        process_take(store, p_["unit"], t)
        made.append(tid)
    ctx.check_cancel()
    return {"made": made, **project_info(store)}


def _threshold(store: TakeStore, max_errors: int | None):
    if max_errors is not None and int(max_errors) != store.max_errors:
        store.data["max_errors"] = int(max_errors)
        store.save()


def job_check(mgr, ctx, project: str, max_errors: int | None = None, hold: dict | None = None, **_):
    """hold: {unit: take id on the timeline} for sentences split/trimmed there (kept, see TakeStore.apply_hold)."""
    store = TakeStore.open(Path(project))
    _threshold(store, max_errors)
    return {**check(store, mgr, ctx, hold), **project_info(store)}


def job_regenerate(mgr, ctx, project: str, max_attempts: int = 3, max_total: int = 8, max_errors: int | None = None,
                   hold: dict | None = None, **_):
    """Bounded: at most max_attempts rounds and attempts per sentence, max_total new takes per round. Every new take is
    inspected before the next round; the existing take-selection policy picks the best (locked units untouched)."""
    store = TakeStore.open(Path(project))
    _threshold(store, max_errors)
    refresh_inspections(store)
    store.apply_hold(hold)
    before = store.flagged()
    snap = {u: {"selected": store.units[u]["selected"], "ids": {t["id"] for t in store.units[u]["takes"]},
                "errors": (store.take(u, store.units[u]["selected"])["inspection"] or {}).get("errors"),
                "detail": (store.take(u, store.units[u]["selected"])["inspection"] or {}).get("detail")}
            for u in before}
    rounds = []
    for _rnd in range(1, max_attempts + 1):
        plan = store.plan_regeneration(max_attempts, max_total, hold=hold)
        if not plan:
            break
        rounds.append([p["unit"] for p in plan])
        ctx.progress("regenerate_round", len(rounds), None, units=rounds[-1])
        generate(store, plan, mgr, ctx)
        check(store, mgr, ctx, hold)
    still = store.flagged()
    outcome = {}
    for u, b in snap.items():                       # per sentence, saved so the Inspector can show it later
        unit = store.units[u]
        new = [t for t in unit["takes"] if t["id"] not in b["ids"]]
        sel = unit["selected"]
        err = (store.take(u, sel)["inspection"] or {}).get("errors") if sel else None
        same = bool(new) and all((t["inspection"] or {}).get("detail") == b["detail"] for t in new)
        result = ("corrected" if u not in still else "improved" if err is not None and b["errors"] is not None
                  and err < b["errors"] else "unchanged")
        if (unit.get("held") or {}).get("take"):
            result = "held"           # a better take exists but the sentence is edited on the timeline
        unit["regen"] = outcome[u] = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "result": result, "new_takes": len(new),
            "before": {"take": b["selected"], "errors": b["errors"]}, "after": {"take": sel, "errors": err},
            "same_error_every_take": same, "attempt_limit": max_attempts}
    store.save()
    return {"rounds": rounds, "corrected": [u for u in before if u not in still], "still_flagged": still,
            "outcome": outcome, **project_info(store)}


def job_decide(mgr, ctx, project: str, action: str, unit: int, take: str | None = None, **_):
    store = TakeStore.open(Path(project))
    acts = {"approve": lambda: store.approve(unit, take), "reject": lambda: store.reject(unit, take),
            "unreject": lambda: store.unreject(unit, take), "unapprove": lambda: store.unapprove(unit),
            "review": lambda: store.review(unit, take), "unreview": lambda: store.unreview(unit)}
    if action not in acts:
        raise JobError(f"Unknown action '{action}'.")
    acts[action]()
    store.save()
    return project_info(store)


def job_restore_units(mgr, ctx, project: str, units: list[dict], **_):
    """Undo/redo of take decisions: put each unit's selection, approval and take statuses back exactly as given.
    Only the decision record changes; take audio files are never touched."""
    store = TakeStore.open(Path(project))
    for st in units:
        u = store.units[int(st["index"])]
        ids = {t["id"] for t in u["takes"]}
        for tid in (st.get("selected"), st.get("approved")):
            if tid is not None and tid not in ids:
                raise JobError(f"Unit {u['index']} has no take '{tid}'.")
        u["selected"], u["approved"] = st.get("selected"), st.get("approved")
        if "held" in st:
            if st["held"]:
                u["held"] = st["held"]
            else:
                u.pop("held", None)
        if "review" in st:
            if st["review"]:
                u["review"] = st["review"]
            else:
                u.pop("review", None)
        for t in u["takes"]:
            if t["id"] in (st.get("statuses") or {}):
                t["status"] = st["statuses"][t["id"]]
    store.save()
    return project_info(store)


def job_compare(mgr, ctx, project: str, unit: int, **_):
    from ..mastering import loudness_match
    store = TakeStore.open(Path(project))
    d = store.folder / "compare" / f"unit{unit:02d}"
    files = []
    for t in store.units[unit]["takes"]:
        ctx.check_cancel()
        i = t["inspection"] or {}
        out = d / f"{t['id']}_{t['status']}_err{i.get('errors')}.wav"
        loudness_match(store.folder / t["wav"], out, -16.0, channels="mono")
        files.append({"take": t["id"], "wav": str(out)})
    return {"folder": str(d), "files": files}


def job_assemble(mgr, ctx, project: str, master: bool = True, **_):
    import numpy as np
    import soundfile as sf
    from ..mastering import master as do_master
    from ..presets import assemble
    store = TakeStore.open(Path(project))
    sel = store.selection()
    missing = [i for i, s in enumerate(sel) if s is None]
    if missing:
        raise JobError(f"Units {missing} have no usable take; run check/regenerate or un-reject a take.")
    pieces, sr = [], None
    ensure_processed(store, ctx)
    for ui, t in enumerate(sel):
        w, sr = sf.read(store.folder / play_rel(store, ui, t), dtype="float32")
        pieces.append(w)
    if store.data["unit"] == "sentence":
        pz = pauses(store)
        w, spans = assemble(pieces, sr, pz if any(x != (store.data["pause_s"] or 0.0) for x in pz)
                            else store.data["pause_s"] or 0.0)
    else:
        w, spans = pieces[0], [(0, len(pieces[0]) / sr)]
    out = store.folder / "final"
    out.mkdir(exist_ok=True)
    clean_partials(out)
    native = out / "final.native.wav"
    atomic_write_wav(native, np.asarray(w, np.float32), sr)
    res = {"native": str(native), "spans_s": [list(s) for s in spans], "takes": [t["id"] for t in sel]}
    if master:
        ctx.check_cancel()
        ctx.progress("master")
        m = get_preset(store.data["preset"])["mastering"]
        dst = out / f"final.{m['preset']}.{m['channels']}.wav"
        tmp = dst.with_name(dst.stem + ".partial.wav")
        rep = do_master(native, tmp, m["preset"], channels=m["channels"])
        os.replace(tmp.with_suffix(".json"), dst.with_suffix(".json"))
        os.replace(tmp, dst)
        rep["output"] = str(dst)
        dst.with_suffix(".json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        res.update(mastered=str(dst), mastering=rep)
    res["unapproved_units"] = [u["index"] for u in store.units if not store.locked(u["index"])]
    (out / "assembly.json").write_text(json.dumps({"takes": res["takes"], "spans_s": res["spans_s"],
                                                   "unapproved_units": res["unapproved_units"]}, indent=2), encoding="utf-8")
    return res


def job_inspect_file(mgr, ctx, audio: str, text: str, out_dir: str, asr: str | None = None,
                     max_sentence_wer: float = 0.0, **_):
    audio, out = Path(audio), Path(out_dir)
    if asr:
        data = json.loads(Path(asr).read_text(encoding="utf-8"))
    else:
        mgr.unload()
        data = transcribe([audio], out, ctx)[0]
    rep = inspect_text(text, data, max_sentence_wer=max_sentence_wer)
    j, m = write_report(rep, out / audio.stem, f"Inspection: {audio.name}")
    return {"overall": rep["overall"], "sentences_flagged": rep["sentences_flagged"], "json": str(j), "markdown": str(m),
            "sentences": rep["sentences"]}


def job_master(mgr, ctx, src: str, dst: str, preset: str, channels: str | None = None, volume_db: float = 0.0,
               **_):
    """volume_db: the Final Voice Studio volume. Mastering normalizes loudness, so the manual volume is kept by moving
    the loudness target by the same amount (the true-peak ceiling still applies)."""
    from ..mastering import load_presets, master
    lufs = None
    if volume_db:
        p = load_presets()[preset]
        lufs = p["lufs"][channels or p.get("default_channels", "stereo")] + float(volume_db)
    return master(src, dst, preset, channels=channels, lufs=lufs)


def job_studio_preview(mgr, ctx, project: str, unit: int, post: dict | None = None, unit_post: dict | None = None,
                       **_):
    """Final Voice Studio preview of NOT yet applied settings for one sentence's selected take. Rendered from the
    original into the same derived file Apply would use (same settings hash), so preview == playback == export."""
    import soundfile as sf
    store = TakeStore.open(Path(project))
    u = store.units[int(unit)]
    t = next(t for t in u["takes"] if t["id"] == u["selected"])
    a = postfx.effective_audio(post or {}, postfx.normalize_unit(unit_post))
    if postfx.is_identity(a):
        return {"unit": int(unit), "wav": str(store.folder / t["wav"]), "play": str(store.folder / t["wav"]),
                "project": project}
    rel = fx_rel(t, a)
    if not (store.folder / rel).is_file():
        w, sr = sf.read(store.folder / t["wav"], dtype="float32")
        (store.folder / "takes" / "fx").mkdir(parents=True, exist_ok=True)
        atomic_write_wav(store.folder / rel, postfx.process(w, sr, a), sr)
    return {"unit": int(unit), "wav": str(store.folder / t["wav"]), "play": str(store.folder / rel),   # as project_info
            "project": project}


def job_measure(mgr, ctx, src: str, project: str | None = None, **_):
    """Final Voice Studio readout: loudness / true peak of the timeline mix (what playback and export use) and the
    narration duration before (original takes) and after adjustment."""
    import soundfile as sf
    from ..mastering import measure
    m = measure(src)
    out = {"lufs": m.integrated, "true_peak": m.true_peak, "adjusted_s": sf.info(src).duration}
    if project:
        store = TakeStore.open(Path(project))
        orig = [sf.info(store.folder / t["wav"]).duration for u in store.units for t in u["takes"]
                if t["id"] == u["selected"]]
        out["original_s"] = sum(orig) + sum(pauses(store)[:max(0, len(orig) - 1)])
    return out


def job_export(mgr, ctx, src: str, dst: str, format: str = "wav24", sample_rate: int = 48000,
               channels: int | None = None, title: str | None = None, artist: str | None = None,
               overwrite: bool = False, codec: dict | None = None, **_):
    from ..export import export
    return export(src, dst, format, sample_rate=sample_rate, channels=channels, title=title, artist=artist,
                  overwrite=overwrite, codec=codec)


def project_info(store_or_path) -> dict:
    store = store_or_path if isinstance(store_or_path, TakeStore) else TakeStore.open(Path(store_or_path))
    refresh_inspections(store)          # results of an older inspector / changed audio never shown as current
    ensure_processed(store)
    pz = pauses(store)
    units = []
    for u in store.units:
        units.append({"index": u["index"], "text": u["text"], "selected": u["selected"], "approved": u["approved"],
                      "review": u.get("review"), "reviewed": store.reviewed(u["index"]),
                      "regen": u.get("regen"), "script_problems": script_problems(u["text"]),
                      "held": u.get("held"),
                      "post": u.get("post") or {}, "gen": u.get("gen") or {}, "pause_after_s": pz[u["index"]],
                      "voice": u.get("voice"), "voice_effective": unit_voice(store, u["index"]),
                      "takes": [{"id": t["id"], "seed": t["seed"], "attempt": t["attempt"], "status": t["status"],
                                 "wav": str(store.folder / t["wav"]),
                                 "play": str(store.folder / play_rel(store, u["index"], t)),
                                 "accent": t.get("accent"),
                                 "voice": t.get("voice") or store.data.get("voice", DEFAULT_VOICE),
                                 "errors": (t["inspection"] or {}).get("errors"),
                                 "wer": (t["inspection"] or {}).get("wer"),
                                 "low_confidence": (t["inspection"] or {}).get("low_confidence"),
                                 "detail": (t["inspection"] or {}).get("detail"),
                                 "kinds": (t["inspection"] or {}).get("kinds"),
                                 "report": (t["inspection"] or {}).get("report"),
                                 "params": t.get("params")} for t in u["takes"]]})
    return {"project": str(store.folder), "preset": store.data["preset"], "unit": store.data["unit"],
            "voice": store.data.get("voice", DEFAULT_VOICE), "base_seed": store.data["base_seed"],
            "pause_s": store.data.get("pause_s"), "post": postfx.normalize(store.data.get("post") or {}),
            "units": units, "flagged": store.flagged(), "max_errors": store.max_errors,
            "reviewed": [u["index"] for u in store.units if store.reviewed(u["index"]) and not store.locked(u["index"])]}


def job_project_info(mgr, ctx, project: str, **_):
    return project_info(project)


def job_create_voice(mgr, ctx, speaker: str, profile: str, name: str, references: list[str], **_):
    """Build a new voice profile from imported reference recordings (consent record must already exist).
    Same method as the Owner Signature Voice: x-vector-only prompt (speaker embedding), model-default sampling."""
    from ..voices import new_profile_files
    ctx.progress("prepare")
    files = new_profile_files(speaker, profile, name, references)        # validates consent, writes reference wav
    ctx.progress("encode")
    eng = mgr.engine()
    items, info, _ = eng.build_prompt(files["reference_wav"], None, x_vector_only=True)
    eng.save_prompt(items, files["prompt_path"], info, {"created_by": "Zero Voice app (Phase 6B)", "voice": name})
    files["finish"](info)
    return {"voice": f"{speaker}/{profile}", "voices": list_voices()}


def job_voice_test(mgr, ctx, voice: str, text: str, out: str, seed: int = 1234, params: dict | None = None, **_):
    """Preview a voice profile: one sentence with model defaults (or given settings) to `out` (never a take)."""
    from ..presets import render_sentence
    resolve(voice)
    ctx.progress("generate")
    w, sr = render_sentence(mgr.engine(), mgr.prompt(voice), text.strip() or "Hello.", seed, trim=True,
                            **_clean_params(params))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_wav(Path(out), w, sr)
    return {"wav": out, "seconds": round(len(w) / sr, 2)}


JOBS = {"list_voices": job_list_voices, "list_presets": job_list_presets, "load": job_load, "unload": job_unload,
        "project_new": job_project_new, "project_info": job_project_info, "generate_units": job_generate_units,
        "check": job_check, "regenerate": job_regenerate, "decide": job_decide, "compare": job_compare,
        "restore_units": job_restore_units, "set_delivery": job_set_delivery, "accent_takes": job_accent_takes,
        "create_voice": job_create_voice, "voice_test": job_voice_test,
        "assemble": job_assemble, "inspect_file": job_inspect_file, "transcribe": job_transcribe, "master": job_master, "export": job_export,
        "measure": job_measure, "studio_preview": job_studio_preview}
