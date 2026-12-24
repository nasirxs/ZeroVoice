"""End-to-end inspector tests with Faster Whisper (requires the approved Whisper model; GPU).
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_inspector_asr.py   (Whisper runs in envs\\whisper subprocesses)
Uses existing generated audio + both approved Signature presets; generates only a short 2-sentence project."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from zerovoice.inspector.report import inspect  # noqa: E402
from zerovoice.inspector.transcribe import DEFAULT_MODEL  # noqa: E402

if not (DEFAULT_MODEL / "model.bin").is_file():
    print(f"SKIP: Whisper model not downloaded yet ({DEFAULT_MODEL})")
    sys.exit(3)
import zv_inspect  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


S = ROOT / "benchmarks" / "scripts"
from zerovoice.paths import VOICES  # noqa: E402  (installed copies: the configured voice library)
styles = VOICES / "owner" / "signature" / "styles"
pod = json.loads((styles / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
hook_text = (S / "07_hook.txt").read_text(encoding="utf-8").strip()
cases = [  # (audio, script, label)
    (styles / pod["native_file"], pod["text"], "approved Signature Podcast Pro"),
    (styles / "signature_viral_hook_s1234.native.wav", hook_text, "approved Signature Viral Hook"),
]
enh = ROOT / "output" / "signature_enhance" / "20261210_run1" / "work"
for v in ("v2_lively_t100_s1234", "v3_paced_s5678"):
    if (enh / "hook" / f"{v}.native.wav").is_file():
        cases.append((enh / "hook" / f"{v}.native.wav", hook_text, f"existing hook {v}"))
tmp = ROOT / "cache" / "tmp" / "asr_test"
shutil.rmtree(tmp, ignore_errors=True)
asr = zv_inspect.transcribe([c[0] for c in cases], tmp / "asr")
for (audio, script, label), a in zip(cases, asr):
    rep = inspect(script, a)
    o = rep["overall"]
    ts = [w["start"] for w in a["words"]]
    check(f"{label}: words+timestamps", len(a["words"]) > 10 and ts == sorted(ts), f"{len(a['words'])} words")
    check(f"{label}: WER computed", 0 <= o["wer"] <= 1, f"WER {o['wer'] * 100:.1f}% errors {o['errors']} "
          f"(S{o['substitution']} D{o['missing']} I{o['unexpected']} R{o['repeated']}) heard: {a['text'][:90]}")
    check(f"{label}: sentence spans inside audio", all(0 <= s["start"] <= s["end"] <= a["duration"] + 0.5 for s in rep["sentences"]))
check("approved takes transcribe closely (WER <= 15%)", all(inspect(c[1], x)["overall"]["wer"] <= 0.15 for c, x in zip(cases[:2], asr[:2])))
bad = inspect((S / "08_podcast.txt").read_text(encoding="utf-8"), asr[1])["overall"]["wer"]
check("wrong script is detected (WER > 60%)", bad > 0.6, f"{bad * 100:.0f}%")

# End-to-end: new project (Qwen) -> check (Whisper) -> bounded regen -> approve -> compare -> assemble
proj = tmp / "proj"
txt = tmp / "two.txt"
txt.write_text("Welcome back to the show. Let's get started.", encoding="utf-8")
py, cli = sys.executable, str(ROOT / "scripts" / "zv_inspect.py")
run = lambda *args: subprocess.run([py, "-I", cli, *args], capture_output=True, text=True)  # noqa: E731
r = run("new", str(proj), "--preset", "signature_podcast_pro", "--script", str(txt))
check("project new (generate then transcribe, sequential)", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
# --max-errors -1 treats every take as flagged, forcing real regeneration through Qwen + Whisper
r = run("regen", str(proj), "--max-attempts", "1", "--max-total", "2", "--max-errors", "-1")
check("bounded regen runs", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
st = json.loads((proj / "takes.json").read_text(encoding="utf-8"))
check("regen created attempt 1 for each unit, no more", [[t["attempt"] for t in u["takes"]] for u in st["units"]] == [[0, 1], [0, 1]])
check("new takes inspected", all(t["inspection"] is not None for u in st["units"] for t in u["takes"]))
r = run("approve", str(proj), "0", "u00_a0"); check("approve", r.returncode == 0)
r = run("regen", str(proj), "--max-attempts", "2", "--max-errors", "-1")
st = json.loads((proj / "takes.json").read_text(encoding="utf-8"))
check("approved unit untouched by regen", [t["id"] for t in st["units"][0]["takes"]] == ["u00_a0", "u00_a1"]
      and st["units"][0]["selected"] == "u00_a0", str([t["id"] for t in st["units"][0]["takes"]]))
check("unapproved unit regenerated up to bound", [t["attempt"] for t in st["units"][1]["takes"]] == [0, 1, 2])
r = run("compare", str(proj), "1"); check("compare", r.returncode == 0 and any((proj / "compare" / "unit01").glob("*.wav")))
r = run("assemble", str(proj)); check("assemble", r.returncode == 0 and (proj / "final" / "final.podcast_pro.stereo.wav").is_file())
r = run("inspect", str(proj / "final" / "final.native.wav"), "--script", str(txt), "--out-dir", str(tmp / "final_rep"))
check("inspect final", r.returncode == 0 and any((tmp / "final_rep").glob("*.inspect.md")), r.stdout.strip()[-150:])
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
