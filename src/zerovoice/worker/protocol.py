"""Zero Voice worker protocol v1: one JSON object per line over stdin (requests) / stdout (events).

Request: {"id": "<client id>", "op": "<op>", "params": {...}}
Events : {"id": <request id or null>, "type": <EVENT>, ...}
  hello      once at start: protocol, pid, engine mode
  accepted   job queued (position)
  started    job began running
  progress   {"stage", "done", "total", ...}
  result     job finished: {"result": {...}}
  error      {"error": message, "kind": exception class}
  cancelled  job stopped (queued jobs never ran; running jobs stop at the next safe point)
  state      engine state changed: {"engine": idle|loading|loaded|unloading, "mode": fast|stock}
  heartbeat  every few seconds: engine, VRAM, RAM, queue
Pure standard library: imported by both the worker (envs\\qwen3tts) and the UI (envs\\app).
"""
from __future__ import annotations

import json

PROTOCOL_VERSION = 1
IMMEDIATE_OPS = {"ping", "status", "cancel", "shutdown", "set_idle_timeout"}
JOB_OPS = {"list_voices", "list_presets", "load", "unload", "project_new", "project_info", "generate_units", "check",
           "regenerate", "decide", "restore_units", "compare", "assemble", "inspect_file", "master", "export",
           "set_delivery", "accent_takes", "create_voice", "voice_test", "transcribe"}  # Phase 6B
EVENTS = {"hello", "accepted", "started", "progress", "result", "error", "cancelled", "state", "heartbeat"}


def encode(msg: dict) -> str:
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"


def decode(line: str) -> dict:
    msg = json.loads(line)
    if not isinstance(msg, dict):
        raise ValueError("message must be a JSON object")
    return msg
