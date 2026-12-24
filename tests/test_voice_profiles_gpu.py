"""Phase 6B voice profiles on the GPU (qwen3tts env, in-process worker jobs). Run:
    envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_voice_profiles_gpu.py
A scratch voices folder under cache\\tmp\\voice_profiles is used (removed afterwards); the real voice_samples folder
is only read (the owner's reference clip stands in for "a new recording")."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice import voices as V  # noqa: E402
from zerovoice.worker import jobs as J  # noqa: E402

WORK = ROOT / "cache" / "tmp" / "voice_profiles"
SRC = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "ref_12s.wav")
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def main():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    real = V.VOICES_DIR
    V.VOICES_DIR = WORK / "voices"
    mgr = J.EngineManager()
    try:
        before = hashlib.sha256(SRC.read_bytes()).hexdigest()
        try:
            J.job_create_voice(mgr, J.NULL, speaker="tester", profile="studio", name="Tester Studio",
                               references=[str(SRC)])
            check(False, "refuses a profile without consent")
        except V.VoiceError:
            check(True, "refuses a profile without consent")
        V.write_consent("tester", "Tester", "This is my own voice", "Test consent (automated test).")
        r = J.job_create_voice(mgr, J.NULL, speaker="tester", profile="studio", name="Tester Studio",
                               references=[str(SRC)])
        check(r["voice"] == "tester/studio" and any(v["id"] == "tester/studio" for v in r["voices"]), "profile listed")
        d = V.resolve("tester/studio")
        check(Path(d["prompt_path"]).is_file() and d["prompt_sha256"] ==
              hashlib.sha256(Path(d["prompt_path"]).read_bytes()).hexdigest(), "prompt saved with SHA-256")
        check((V.VOICES_DIR / "tester" / "reference" / SRC.name).read_bytes() == SRC.read_bytes(),
              "original recording copied byte for byte")
        check(hashlib.sha256(SRC.read_bytes()).hexdigest() == before, "source recording untouched")
        out = WORK / "test.wav"
        t = J.job_voice_test(mgr, J.NULL, voice="tester/studio", text="Hello, this is a quick voice test.",
                             out=str(out))
        check(out.is_file() and 1.0 < t["seconds"] < 10, f"voice test generated ({t['seconds']} s)")
        o = J.job_voice_test(mgr, J.NULL, voice="tester/studio",
                             text="Hello, this is a quick voice test.", out=str(WORK / "test2.wav"))
        import soundfile as sf
        a, _ = sf.read(out, dtype="float32"); b, _ = sf.read(WORK / "test2.wav", dtype="float32")
        check(a.shape == b.shape and (a == b).all(), "voice test reproducible (same seed)")
        prof = json.loads((V.VOICES_DIR / "tester" / "signature" / "studio.json").read_text(encoding="utf-8"))
        check(prof["default"] is False and prof["tone_reference"] == ["signature/studio_reference.wav"],
              "profile JSON: not default, tone reference recorded")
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
