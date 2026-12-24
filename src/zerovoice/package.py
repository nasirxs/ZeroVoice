"""Video Production Package (Phase 6J-B): one folder or ZIP with the final narration WAV and every timing file,
all measured on that exact WAV. Reuses the timeline mixer, the mastering output, export.export, mastering.measure
and the 6J-A metadata / subtitle writers. Pure Python (no Qt); the app runs it on a worker thread.

Layout (all paths relative, forward slashes):
    manifest.json                     zerovoice.production-package v1 (see PRODUCTION_PACKAGE.md)
    audio/<name>.wav                  final narration (48 kHz, 24- or 16-bit PCM, mono / stereo)
    subtitles/<name>.srt | .vtt       captions
    text/<name>.txt | .csv            transcript, sentence rows
    text/<name>.chapters.txt          YouTube chapters (when valid)
    data/<name>.json                  zerovoice.timeline-metadata (sample positions)
    data/<name>.sections.json         section timing + chapters
    report/<name>.report.json | .md   audio quality + inspection report
"""
from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path

from . import metadata as M

SCHEMA, VERSION, SR = "zerovoice.production-package", 1, M.SR
SUPPLEMENTS = ("srt", "vtt", "txt", "chapters", "csv", "json", "sections", "report")
SUB_DIR = {"srt": "subtitles", "vtt": "subtitles", "txt": "text", "chapters": "text", "csv": "text", "json": "data",
           "sections": "data", "report": "report"}
SHORTS_MAX_S = 180.0                     # YouTube Shorts length (a warning, never a limit)


class PackageError(RuntimeError):
    pass


class Cancelled(PackageError):
    pass


_sha = M.file_sha256


def final_audio(src: Path, dst: Path, channels: int, bits: int) -> dict:
    """The package WAV from the rendered (or mastered) 48 kHz file: copied bit-exactly when it already has the requested
    format, otherwise converted once by export.export (channels / bit depth only; timing unchanged)."""
    import soundfile as sf
    info = sf.info(str(src))
    want = {16: "PCM_16", 24: "PCM_24"}[bits]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if info.samplerate == SR and info.channels == channels and info.subtype == want and info.format == "WAV":
        shutil.copyfile(src, dst)
        how = "copied (already compliant, not reprocessed)"
    else:
        from .export import export
        export(src, dst, "wav", sample_rate=SR, channels=channels, codec={"bit_depth": bits}, overwrite=True)
        how = f"converted once ({info.channels} ch {info.subtype} -> {channels} ch PCM_{bits})"
    out = sf.info(str(dst))
    return {"frames": out.frames, "sample_rate": out.samplerate, "channels": out.channels, "subtype": out.subtype,
            "how": how}


def inspection(meta: dict) -> dict:
    """Unresolved speech errors and stale data from the metadata segments (never invented: 'unavailable' when no
    inspection exists)."""
    segs = meta["segments"]
    insp = [s for s in segs if s.get("inspection")]
    errs = [s["id"] for s in insp if (s["inspection"].get("errors") or 0) > 0]
    issues = [f"{s['id']}: {x}" for s in segs for x in s.get("issues") or []]
    stale = [w for w in meta.get("warnings") or [] if "stale" in w.lower() or "changed" in w.lower()]
    status = "unavailable" if not insp else "errors" if errs else "warnings" if (issues or stale) else "ok"
    return {"status": status, "inspected_segments": len(insp), "segments": len(segs), "unresolved_errors": errs,
            "issues": issues, "stale": stale}


def coverage(meta: dict, cl: list[dict]) -> dict:
    speech = [s for s in meta["segments"] if s.get("kind") != "silence"]
    with_text = [s for s in speech if s.get("text") and s.get("text_status") != "unavailable"]
    return {"segments": len(speech), "with_text": len(with_text),
            "ratio": round(len(with_text) / len(speech), 4) if speech else 0.0, "cues": len(cl),
            "cue_timing": {k: sum(c["timing"] == k for c in cl) for k in sorted({c["timing"] for c in cl})},
            "missing": M.needs_transcription(meta)}


def report_md(r: dict) -> str:
    a, q, i, c = r["audio"], r["quality"], r["inspection"], r["subtitles"]
    lines = [f"# Audio quality and inspection report — {r['name']}", "",
             f"- Audio: {a['file']} · {a['sample_rate']} Hz · {a['bit_depth']}-bit · {a['channels']} ch · "
             f"{a['duration_s']:.3f} s ({a['frames']} samples) · {a['source']}",
             f"- Loudness: {q['integrated_lufs']:.1f} LUFS integrated · true peak {q['true_peak_dbtp']:.1f} dBTP",
             f"- Subtitles: {c['cues']} cues · {c['with_text']}/{c['segments']} parts have text",
             f"- Inspection: {i['status']}" + (f" · unresolved errors in {', '.join(i['unresolved_errors'])}"
                                               if i["unresolved_errors"] else ""), ""]
    if r["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in r["warnings"]] + [""]
    return "\n".join(lines)


def build(project, audio, *, name: str, out: Path, zip_: bool = False, source: str = "mix",
          master: Path | None = None, master_preset: str | None = None, channels: int = 2, bits: int = 24,
          kind: str = "long", include=SUPPLEMENTS, info=None, key_map=None, kinds=None, final_asr=None,
          production_id: str = "", project_name: str = "", sections=None, subtitle_opts=None,
          cancel=lambda: False, progress=lambda stage, frac=None: None) -> dict:
    """Write the package to `out` (a folder, or a .zip when zip_). `out` must not exist (the caller confirms and
    passes overwrite by removing nothing: an existing target is replaced only after the new package validates).
    Returns the manifest. Raises PackageError (nothing left behind) or Cancelled."""
    from .app.production import write_mix
    from .mastering import measure
    L = project.length
    if L <= 0:
        raise PackageError("The timeline is empty.")
    name = M.safe_filename(name)
    out = Path(out)
    stage = out.parent / f".{out.name}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    so = {"max_chars": 42, "max_lines": 2, "max_dur": 6.0, **(subtitle_opts or {})}
    include = [k for k in SUPPLEMENTS if k in include]

    def step(stage_name, frac):
        if cancel():
            raise Cancelled("Cancelled; nothing was written.")
        progress(stage_name, frac)
    try:
        stage.mkdir(parents=True)
        step("Rendering the final narration", 0.05)
        if source == "mastered":
            if not master or not Path(master).is_file():
                raise PackageError("The mastered audio is missing; master the timeline first.")
            import soundfile as sf
            if sf.info(str(master)).frames != L:
                raise PackageError("The master does not match the timeline length; master again.")
            rendered = Path(master)
        else:
            rendered = write_mix(project, audio, 0, L, stage / "_render.wav")       # rendered once
        step("Writing the WAV", 0.35)
        wav = stage / "audio" / f"{name}.wav"
        fa = final_audio(rendered, wav, channels, bits)
        if rendered.parent == stage:
            rendered.unlink()
        if fa["frames"] != L:
            raise PackageError(f"Rendered {fa['frames']} samples, the timeline has {L}.")
        wav_sha = _sha(wav)
        step("Measuring loudness", 0.5)
        m = measure(str(wav))
        sil = M.measure_silence(wav)
        step("Writing subtitles and timing", 0.65)
        exd = {"file": wav.name, "sha256": wav_sha, "format": "wav", "source": source, "lossy": False,
               "sample_rate": SR, "channels": channels, "frames": L}
        meta = M.build(project, a=0, b=L, info=info or {}, key_map=key_map or {}, kinds=kinds or {}, export=exd,
                       production_id=production_id, project_name=project_name or name, final_asr=final_asr,
                       silence=sil, sections=sections)
        cl = M.cues(meta, so["max_chars"], so["max_lines"], so["max_dur"])
        warnings = list(meta.get("warnings") or [])
        if not cl and any(k in include for k in ("srt", "vtt", "txt")):
            raise PackageError(M.EMPTY)                    # never an empty subtitle / transcript file
        cov = coverage(meta, cl)
        if cov["missing"]:
            warnings.append(f"{len(cov['missing'])} part(s) have no known text: their subtitles are missing.")
        if "chapters" in include and not meta.get("chapters"):
            include = [k for k in include if k != "chapters"]
            warnings.append("No chapters (sections marked as chapters): chapters file not included.")
        if kind == "short" and L / SR > SHORTS_MAX_S:
            warnings.append(f"Shorts: {L / SR:.1f} s is longer than {SHORTS_MAX_S:.0f} s.")
        insp = inspection(meta)
        if insp["unresolved_errors"]:
            warnings.append(f"Unresolved speech errors in {len(insp['unresolved_errors'])} segment(s).")
        fm = [k for k in ("srt", "vtt", "txt", "csv", "json", "chapters") if k in include]
        if fm:
            tmp = stage / "_meta"
            for p in M.write_all(meta, tmp / name, fm, so["max_chars"], so["max_lines"], so["max_dur"]):
                k = next(k for k in fm if p.name == M.target(Path(name), k).name)
                d = stage / SUB_DIR[k]; d.mkdir(exist_ok=True)
                os.replace(p, d / p.name)
            shutil.rmtree(tmp)
        if "sections" in include:
            (stage / "data").mkdir(exist_ok=True)
            (stage / "data" / f"{name}.sections.json").write_text(json.dumps(
                {"schema": "zerovoice.sections", "version": 1, "positions_rate": SR, "audio_sha256": wav_sha,
                 "sections": meta.get("sections") or [], "chapters": meta.get("chapters")}, ensure_ascii=False,
                indent=2), encoding="utf-8")
        audio_d = {"file": f"audio/{wav.name}", "format": "wav", "codec": f"pcm_s{bits}le", "sample_rate": SR,
                   "bit_depth": bits, "channels": channels, "frames": L, "duration_s": round(L / SR, 6),
                   "sha256": wav_sha, "source": source, "mastering_preset": master_preset if source == "mastered"
                   else None, "processing": fa["how"]}
        quality = {"integrated_lufs": round(m.integrated, 2), "true_peak_dbtp": round(m.true_peak, 2)}
        if quality["true_peak_dbtp"] > -1.0:
            warnings.append(f"True peak {quality['true_peak_dbtp']:.1f} dBTP is above -1 dBTP (master for upload).")
        rep = {"schema": "zerovoice.package-report", "version": 1, "name": name, "audio": {**audio_d, "file": wav.name},
               "quality": quality, "subtitles": cov, "inspection": insp, "warnings": warnings}
        if "report" in include:
            (stage / "report").mkdir(exist_ok=True)
            (stage / "report" / f"{name}.report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
            (stage / "report" / f"{name}.report.md").write_text(report_md(rep), encoding="utf-8")
        step("Validating the package", 0.85)
        files = []
        for p in sorted(x for x in stage.rglob("*") if x.is_file()):
            rel = p.relative_to(stage).as_posix()
            files.append({"path": rel, "role": _role(rel), "bytes": p.stat().st_size, "sha256": _sha(p)})
        man = {"schema": SCHEMA, "version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "app": "Zero Voice", "name": name, "production_id": production_id or None,
               "production_key": meta.get("production_key") or M.safe_key(production_id or name),
               "kind": kind, "audio": audio_d, "quality": quality, "positions_rate": SR,
               "sections": {"count": len(meta.get("sections") or []), "chapters": len(meta.get("chapters") or [])},
               "subtitles": {k: cov[k] for k in ("cues", "segments", "with_text", "ratio", "cue_timing")},
               "inspection": {k: insp[k] for k in ("status", "unresolved_errors", "stale")},
               "warnings": warnings, "files": files}
        (stage / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        validate(stage)
        step("Finishing", 0.95)
        _finish(stage, out, zip_)
        progress("Done", 1.0)
        return man
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _role(rel: str) -> str:
    if rel.startswith("audio/"):
        return "narration"
    for suf, role in ((".srt", "subtitles_srt"), (".vtt", "subtitles_vtt"), (".chapters.txt", "chapters"),
                      (".sections.json", "sections"), (".report.json", "report"), (".report.md", "report_text"),
                      (".txt", "transcript"), (".csv", "sentences"), (".json", "timeline")):
        if rel.endswith(suf):
            return role
    return "other"


def validate(root: Path) -> dict:
    """Completeness + integrity: every listed file exists with its size and SHA-256, nothing unlisted, the WAV has the
    stated sample count, and every timing file refers to that exact WAV (checksum / sample range)."""
    import soundfile as sf
    root = Path(root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != SCHEMA:
        raise PackageError("Not a Zero Voice production package.")
    listed = {f["path"] for f in man["files"]}
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"manifest.json"}
    if listed != present:
        raise PackageError(f"Package incomplete or has extra files: {sorted(listed ^ present)}")
    for f in man["files"]:
        p = root / f["path"]
        if p.stat().st_size != f["bytes"] or _sha(p) != f["sha256"] or not f["bytes"]:
            raise PackageError(f"Checksum or size mismatch: {f['path']}")
    a = man["audio"]
    info = sf.info(str(root / a["file"]))
    if (info.frames, info.samplerate, info.channels) != (a["frames"], a["sample_rate"], a["channels"]):
        raise PackageError("The WAV does not match the manifest.")
    for f in man["files"]:
        p = root / f["path"]
        if f["role"] == "timeline":
            t = json.loads(p.read_text(encoding="utf-8"))
            if (t.get("audio") or {}).get("sha256") != a["sha256"] or t["timeline"]["frames_48k"] != a["frames"]:
                raise PackageError("The timeline JSON does not describe the package WAV.")
        elif f["role"] == "sections" and json.loads(p.read_text(encoding="utf-8"))["audio_sha256"] != a["sha256"]:
            raise PackageError("The sections file does not describe the package WAV.")
        elif f["role"] in ("subtitles_srt", "subtitles_vtt"):
            last = [ln for ln in p.read_text(encoding="utf-8").splitlines() if "-->" in ln]
            if not last:
                raise PackageError(f"Empty subtitles: {f['path']}")
            end = last[-1].split("-->")[1].strip().split()[0].replace(",", ".")
            h, mi, s = end.split(":")
            if (int(h) * 3600 + int(mi) * 60 + float(s)) * a["sample_rate"] > a["frames"] + a["sample_rate"] // 1000:
                raise PackageError(f"Subtitles run past the end of the audio: {f['path']}")
    return man


def _finish(stage: Path, out: Path, zip_: bool):
    """Move the validated staging folder into place. An existing target (overwrite confirmed by the caller) is only
    removed after the new package is complete."""
    old = out.with_name(f".{out.name}.old")
    shutil.rmtree(old, ignore_errors=True)
    if old.exists():
        old.unlink()
    if zip_:
        tmp = out.with_name(out.name + ".partial")
        with zipfile.ZipFile(tmp, "w") as z:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(stage).as_posix()
                    z.write(p, rel, zipfile.ZIP_STORED if rel.endswith(".wav") else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise PackageError("The ZIP file failed its integrity check.")
        if out.exists():
            os.replace(out, old)
        os.replace(tmp, out)
        shutil.rmtree(stage)
    else:
        if out.exists():
            os.replace(out, old)
        os.replace(stage, out)
    if old.is_dir():
        shutil.rmtree(old, ignore_errors=True)
    elif old.exists():
        old.unlink()


def open_package(path: Path, into: Path | None = None) -> dict:
    """Validate a package folder or ZIP (ZIP: extracted to `into`). Standard library + soundfile only."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        into = Path(into or path.with_suffix(""))
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in Path(n).parts:
                    raise PackageError(f"Unsafe path in ZIP: {n}")
            z.extractall(into)
        path = into
    return validate(path)
