"""Worker protocol, server queue/cancel logic, voice consent and export (no GPU, no models, ~10 s).
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_worker_protocol.py"""
import io
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice import voices  # noqa: E402
from zerovoice.export import ExportError, export, probe  # noqa: E402
from zerovoice.worker import jobs, server  # noqa: E402
from zerovoice.worker.protocol import decode, encode  # noqa: E402

fails = 0
TMP = ROOT / "cache" / "tmp" / "worker_protocol_test"
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


# --- protocol framing ---
m = {"id": "a1", "op": "ping", "params": {"text": "naïve “quote”\nline"}}
line = encode(m)
check("encode is one line", line.endswith("\n") and line.count("\n") == 1)
check("decode round-trip (unicode, newline in payload)", decode(line) == m)
try:
    decode("[1,2]"); ok = False
except ValueError:
    ok = True
check("non-object rejected", ok)

# --- voices: consent + integrity ---
v = voices.list_voices()
if (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature").is_dir():     # not published
    check("owner voice listed with consent", any(x["id"] == voices.DEFAULT_VOICE and x["consent"] for x in v))
fake = TMP / "voices"
(fake / "guest" / "signature").mkdir(parents=True)
(fake / "guest" / "signature" / "g.prompt.pt").write_bytes(b"x")
(fake / "guest" / "signature" / "g.json").write_text(json.dumps({"prompt_file": "g.prompt.pt", "prompt_sha256": "0" * 64}))
for label, fn in [("voice without consent refused", lambda: voices.resolve("guest/g", root=fake)),
                  ("unknown voice refused", lambda: voices.resolve("nobody/x", root=fake))]:
    try:
        fn(); ok = False
    except voices.VoiceError:
        ok = True
    check(label, ok)
(fake / "guest" / "consent.md").write_text("test consent")
try:
    voices.resolve("guest/g", root=fake); ok = False
except voices.VoiceError as e:
    ok = "SHA-256" in str(e)
check("changed prompt refused (hash mismatch)", ok)

# --- export ---
sr = 24000
t = np.arange(sr * 2) / sr
src = TMP / "tone.wav"
sf.write(src, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr, subtype="FLOAT")
before = src.read_bytes()
for fmt, codec in [("wav24", "pcm_s24le"), ("wav32f", "pcm_f32le"), ("flac", "flac"), ("mp3_320", "mp3"), ("mp3_v0", "mp3")]:
    r = export(src, TMP / f"out_{fmt}", fmt, title="Test")
    check(f"export {fmt}", r["codec"] == codec and r["sample_rate"] == 48000 and abs(r["duration"] - 2.0) < 0.06,
          f"{r['codec']} {r['sample_rate']} Hz {r['duration']:.3f}s")
check("flac is 24-bit", probe(TMP / "out_flac.flac")["bits"] == "24")
check("source untouched", src.read_bytes() == before)
for label, fn in [("unknown format refused", lambda: export(src, TMP / "x", "ogg9")),
                  ("overwrite refused", lambda: export(src, src, "wav24"))]:
    try:
        fn(); ok = False
    except ExportError:
        ok = True
    check(label, ok)


# --- server: immediate ops, queue, cancel (fake jobs, no GPU) ---
class Out(io.StringIO):
    def events(self):
        return [decode(x) for x in self.getvalue().splitlines() if x.strip()]


def slow_job(mgr, ctx, steps=50, **_):
    for i in range(steps):
        ctx.check_cancel()
        ctx.progress("fake", i, steps)
        time.sleep(0.02)
    return {"steps": steps}


jobs.JOBS["list_voices"] = slow_job          # patched in-process only
jobs.JOBS["list_presets"] = lambda mgr, ctx, **_: (_ for _ in ()).throw(RuntimeError("boom"))
server.JOBS = jobs.JOBS
out = Out()
srv = server.Server(out, idle_timeout=600, heartbeat_s=60)
th = threading.Thread(target=srv.run, daemon=True)
th.start()
srv.handle({"id": "p", "op": "ping"})
srv.handle({"id": "u", "op": "no_such_op"})
srv.handle({"op": "list_voices"})                        # job without id
srv.handle({"id": "j1", "op": "list_voices", "params": {"steps": 50}})
srv.handle({"id": "j2", "op": "list_voices", "params": {"steps": 3}})
srv.handle({"id": "j3", "op": "list_presets"})
time.sleep(0.2)
srv.handle({"id": "c2", "op": "cancel", "params": {"job": "j2"}})  # queued -> never runs
srv.handle({"id": "c1", "op": "cancel", "params": {"job": "j1"}})  # running -> stops at next check
srv.handle({"id": "cx", "op": "cancel", "params": {"job": "zzz"}})
deadline = time.time() + 5
while time.time() < deadline and not any(e["id"] == "j3" and e["type"] in ("error", "result") for e in out.events()):
    time.sleep(0.05)
srv.handle({"id": "s", "op": "status"})
srv.handle({"id": "sd", "op": "shutdown"})
th.join(5)
ev = out.events()
by = lambda i: [e for e in ev if e["id"] == i]  # noqa: E731
check("ping answered", by("p") and by("p")[0]["result"]["pong"] is True)
check("unknown op -> error", by("u") and by("u")[0]["type"] == "error")
check("job without id -> error", any(e["id"] is None and e["type"] == "error" for e in ev))
j1 = [e["type"] for e in by("j1")]
check("running job cancelled mid-way", j1[:2] == ["accepted", "started"] and j1[-1] == "cancelled"
      and 0 < j1.count("progress") < 50, f"{j1.count('progress')} progress events")
check("queued job cancelled before start", [e["type"] for e in by("j2")] == ["accepted", "cancelled"]
      and by("j2")[-1]["stage"] == "queued")
check("failing job -> error event, server continues", by("j3")[-1]["type"] == "error" and by("j3")[-1]["kind"] == "RuntimeError"
      and by("s") and by("s")[0]["type"] == "result")
check("cancel of unknown job -> error", by("cx")[0]["type"] == "error")
check("shutdown stops loop", not th.is_alive() and by("sd")[0]["result"]["shutting_down"])

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
