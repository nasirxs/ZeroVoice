"""Whole workflow without any human voice (GPU; needs the Base, VoiceDesign and Whisper models). Run:
    envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_public_workflow_gpu.py
VoiceDesign invents a voice; that clip becomes a voice profile, which narrates a two-sentence project that is inspected,
approved, assembled, mastered and exported. Everything is written to cache\\tmp\\public_workflow and removed afterwards."""
import hashlib
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from zerovoice import accent, voices as V  # noqa: E402
from zerovoice.export import probe  # noqa: E402
from zerovoice.presets import load_style_presets  # noqa: E402
from zerovoice.worker import jobs as J  # noqa: E402

WORK = ROOT / "cache" / "tmp" / "public_workflow"
REFERENCE = ("This voice was invented by a computer for an automated test. It belongs to nobody. The quick brown fox jumps "
             "over the lazy dog, and the calm river keeps flowing towards the sea.")
SCRIPT = "Welcome to the first episode. Today we look at how bridges carry heavy loads."
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def main():
    missing = [m for m in ("Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-TTS-12Hz-1.7B-VoiceDesign", "faster-whisper-large-v3")
               if not (ROOT / "models" / m).is_dir()]
    if missing:
        print("skipped: models not installed:", ", ".join(missing))
        return 0
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    real, V.VOICES_DIR = V.VOICES_DIR, WORK / "voices"
    mgr = J.EngineManager()
    try:
        w = accent.design([{"text": REFERENCE, "seed": 7}], "us", "podcast")[0]
        ref = WORK / "invented.wav"; sf.write(ref, w, accent.OUT_SR, subtype="PCM_24")
        check(len(w) / accent.OUT_SR > 5 and np.abs(w).max() > 0.05, f"voice invented ({len(w) / accent.OUT_SR:.1f} s)")

        new = dict(speaker="invented", profile="voice", name="Invented voice", references=[str(ref)])
        try:
            J.job_create_voice(mgr, J.NULL, **new); check(False, "a profile without consent is refused")
        except V.VoiceError:
            check(True, "a profile without consent is refused")
        V.write_consent("invented", "Nobody", "Synthetic voice", "Invented by VoiceDesign for an automated test.")
        r = J.job_create_voice(mgr, J.NULL, **new)
        check([v["id"] for v in r["voices"]] == ["invented/voice"], "voice profile created")

        project = str(WORK / "demo")
        preset = next(k for k in load_style_presets() if k.endswith("podcast_pro"))
        J.job_project_new(mgr, J.NULL, project=project, preset=preset, script=SCRIPT, voice="invented/voice")
        n = len(J.job_project_info(mgr, J.NULL, project=project)["units"])
        check(n == 2, f"script split into sentences ({n})")
        J.job_generate_units(mgr, J.NULL, project=project, units=list(range(n)), inspect=False)
        J.job_check(mgr, J.NULL, project=project)
        info = J.job_project_info(mgr, J.NULL, project=project)
        check(all(u["takes"] and u["selected"] for u in info["units"]), "every sentence has a selected take")
        errors = [t.get("errors") for u in info["units"] for t in u["takes"] if t["id"] == u["selected"]]
        check(errors == [0] * n, f"Whisper hears the script in every sentence (errors: {errors})")

        for u in info["units"]:
            J.job_decide(mgr, J.NULL, project=project, action="approve", unit=u["index"], take=u["selected"])
        a = J.job_assemble(mgr, J.NULL, project=project)
        wavs = sorted(Path(project).rglob("*.wav"), key=lambda p: p.stat().st_mtime)
        master = Path(a["master"]) if isinstance(a.get("master"), str) else wavs[-1]
        i = sf.info(str(master))
        check((i.samplerate, i.subtype) == (48000, "PCM_24"), f"mastered to 48 kHz / 24-bit ({i.duration:.1f} s)")
        h = hashlib.sha256(master.read_bytes()).hexdigest()
        mp3 = WORK / "demo.mp3"
        J.job_export(mgr, J.NULL, src=str(master), dst=str(mp3), format="mp3")
        check(mp3.stat().st_size > 10000 and bool(probe(mp3)), "MP3 export readable")
        check(hashlib.sha256(master.read_bytes()).hexdigest() == h, "master unchanged by the export")
    except Exception:
        traceback.print_exc()
        fails.append("exception")
    finally:
        mgr.unload()
        V.VOICES_DIR = real
        shutil.rmtree(WORK, ignore_errors=True)
    print(f"{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
