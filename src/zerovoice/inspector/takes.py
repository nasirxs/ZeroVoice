"""Take store: per-unit (sentence or clip) alternative takes, inspection results, manual approval, and
bounded automatic regeneration planning. Pure Python; persisted as takes.json in a project folder.

Rules
- Approved units are locked: never regenerated, never re-selected automatically.
- Automatic selection only chooses among candidates of unlocked units (fewest errors, then earliest attempt).
- Regeneration is bounded per unit (max_attempts) and per run (max_total); seeds follow presets.sentence_seed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..presets import sentence_seed


class TakeStore:
    def __init__(self, folder: Path, data: dict):
        self.folder, self.data = Path(folder), data

    # ---------- persistence ----------
    @classmethod
    def create(cls, folder: Path, preset_name: str, preset: dict, units: list[str], unit: str, script: str):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "takes.json").exists():
            raise FileExistsError(f"Project already exists: {folder}")
        g = preset["generation"]
        data = {"format": 1, "preset": preset_name, "unit": unit, "base_seed": g["seed"],
                "pause_s": g.get("sentence_pause_s"), "script": script, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "units": [{"index": i, "text": t, "takes": [], "selected": None, "approved": None} for i, t in enumerate(units)],
                "log": []}
        s = cls(folder, data)
        s.save()
        return s

    @classmethod
    def open(cls, folder: Path):
        folder = Path(folder)
        return cls(folder, json.loads((folder / "takes.json").read_text(encoding="utf-8")))

    def save(self):
        tmp = self.folder / "takes.json.tmp"
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        for i in range(20):  # atomic rename; retry briefly if a reader (UI) has takes.json open on Windows
            try:
                tmp.replace(self.folder / "takes.json")
                break
            except PermissionError:
                if i == 19:
                    raise
                time.sleep(0.05)

    def _log(self, msg: str):
        self.data["log"].append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}")

    # ---------- takes ----------
    @property
    def units(self) -> list[dict]:
        return self.data["units"]

    def take(self, u: int, take_id: str) -> dict:
        for t in self.units[u]["takes"]:
            if t["id"] == take_id:
                return t
        raise KeyError(f"No take '{take_id}' in unit {u}")

    def add_take(self, u: int, wav_rel: str, seed: int, attempt: int, take_id: str | None = None,
                 select: bool = True, **extra) -> dict:
        t = {"id": take_id or f"u{u:02d}_a{attempt}", "seed": seed, "attempt": attempt, "wav": wav_rel,
             "inspection": None, "status": "candidate", **extra}
        self.units[u]["takes"].append(t)
        if select and self.units[u]["selected"] is None:
            self.units[u]["selected"] = t["id"]
        self._log(f"add {t['id']} seed={seed}")
        return t

    def set_inspection(self, u: int, take_id: str, summary: dict):
        self.take(u, take_id)["inspection"] = summary

    # ---------- manual decisions ----------
    def approve(self, u: int, take_id: str):
        t = self.take(u, take_id)
        if t["status"] == "rejected":
            raise ValueError(f"{take_id} was rejected; un-reject it first")
        for x in self.units[u]["takes"]:
            if x["status"] == "approved":
                x["status"] = "candidate"
        t["status"] = "approved"
        self.units[u]["approved"] = self.units[u]["selected"] = take_id
        self._log(f"approve unit {u} -> {take_id} (manual)")

    def unapprove(self, u: int):
        a = self.units[u]["approved"]
        if a:
            self.take(u, a)["status"] = "candidate"
            self.units[u]["approved"] = None
            self._log(f"unapprove unit {u} ({a})")

    def reject(self, u: int, take_id: str):
        if self.units[u]["approved"] == take_id:
            raise ValueError("Cannot reject the approved take; unapprove first")
        self.take(u, take_id)["status"] = "rejected"
        if self.units[u]["selected"] == take_id:
            self.units[u]["selected"] = None
            self.auto_select(only=[u])
        self._log(f"reject {take_id}")

    def unreject(self, u: int, take_id: str):
        self.take(u, take_id)["status"] = "candidate"

    def locked(self, u: int) -> bool:
        return self.units[u]["approved"] is not None

    # ---------- automatic ----------
    @staticmethod
    def _score(t: dict) -> tuple:
        i = t["inspection"] or {}
        return (i.get("errors", 10**6), i.get("low_confidence", 10**6), t["attempt"])

    def auto_select(self, only: list[int] | None = None, hold: dict | None = None) -> list[int]:
        """hold: {unit: take id} of sentences split/trimmed on the timeline — their audio cannot be replaced without
        losing the edits, so the take actually on the timeline stays selected (inspection = what is heard)."""
        changed = []
        for u in self.units:
            if (only is not None and u["index"] not in only) or self.locked(u["index"]) or u["index"] in (hold or {}):
                continue
            cur = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
            if cur is not None and cur.get("accent"):
                continue        # an experimental accent take is only ever chosen by the user, and kept
            cands = [t for t in u["takes"] if t["status"] == "candidate" and t["inspection"] is not None
                     and not t.get("accent")]
            if not cands:
                continue
            best = min(cands, key=self._score)["id"]
            if best != u["selected"]:
                u["selected"] = best
                changed.append(u["index"])
                self._log(f"auto-select unit {u['index']} -> {best}")
        return changed

    @property
    def max_errors(self) -> int:
        """Error threshold of the project (Regeneration limits), saved with it so every view agrees."""
        return int(self.data.get("max_errors", 0) or 0)

    def reviewed(self, u: int) -> bool:
        """The owner listened to the take in use and accepted it despite the reported errors. Applies only to that
        exact take: a new selection is checked again. The errors stay in the report."""
        r = self.units[u].get("review")
        return bool(r) and r.get("take") == self.units[u]["selected"]

    def review(self, u: int, take_id: str | None = None):
        take_id = take_id or self.units[u]["selected"]
        if take_id is None or take_id != self.units[u]["selected"]:
            raise ValueError("Only the take in use can be marked as reviewed")
        ins = self.take(u, take_id)["inspection"] or {}
        self.units[u]["review"] = {"take": take_id, "errors": ins.get("errors"),
                                   "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self._log(f"reviewed unit {u} ({take_id})")

    def unreview(self, u: int):
        if self.units[u].pop("review", None):
            self._log(f"review removed unit {u}")

    def flagged(self, max_errors: int | None = None) -> list[int]:
        """Unlocked units whose take in use has more errors than the threshold and no review exception."""
        max_errors = self.max_errors if max_errors is None else max_errors
        out = []
        for u in self.units:
            if self.locked(u["index"]) or u["selected"] is None or self.reviewed(u["index"]):
                continue
            ins = self.take(u["index"], u["selected"])["inspection"]
            if ins is not None and ins["errors"] > max_errors:
                out.append(u["index"])
        return out

    def best_candidate(self, u: int) -> dict | None:
        c = [t for t in self.units[u]["takes"] if t["status"] == "candidate" and t["inspection"] is not None
             and not t.get("accent")]
        return min(c, key=self._score) if c else None

    def apply_hold(self, hold: dict | None):
        """Sentences edited on the timeline: keep the take that is really there selected and record whether a better
        take exists that could not be applied (`held`). Other units: no `held` note."""
        hold = {int(k): v for k, v in (hold or {}).items()}
        for u in self.units:
            i = u["index"]
            if i not in hold or self.locked(i):
                u.pop("held", None)
                continue
            if hold[i] in {t["id"] for t in u["takes"]} and u["selected"] != hold[i]:
                u["selected"] = hold[i]
                self._log(f"hold unit {i} -> {hold[i]} (edited on the timeline)")
            cur = self.take(i, u["selected"])["inspection"] if u["selected"] else None
            best = self.best_candidate(i)
            if best and best["id"] != u["selected"] and cur is not None and \
                    self._score(best) < self._score(self.take(i, u["selected"])):
                u["held"] = {"take": best["id"], "errors": best["inspection"]["errors"], "current": u["selected"],
                             "current_errors": cur["errors"], "reason": "edited"}
            else:
                u["held"] = {"take": None, "current": u["selected"], "reason": "edited"}

    def plan_regeneration(self, max_attempts: int = 3, max_total: int = 8, max_errors: int | None = None,
                          hold: dict | None = None) -> list[dict]:
        """Bounded plan: one new attempt per flagged unlocked unit, up to max_attempts per unit and max_total overall.
        A sentence edited on the timeline that already has a take within the threshold gets no more attempts (it
        cannot be applied automatically anyway)."""
        plan = []
        thr = self.max_errors if max_errors is None else max_errors
        for u in self.flagged(max_errors):
            unit = self.units[u]
            b = self.best_candidate(u) if u in {int(k) for k in (hold or {})} else None
            if b is not None and b["inspection"]["errors"] <= thr:
                continue
            attempts = max((t["attempt"] for t in unit["takes"]), default=-1)
            if attempts + 1 > max_attempts:
                continue
            if len(plan) >= max_total:
                break
            nxt = attempts + 1
            idx = u if self.data["unit"] == "sentence" else 0
            plan.append({"unit": u, "attempt": nxt, "seed": sentence_seed(self.data["base_seed"], idx, nxt),
                         "text": unit["text"]})
        return plan

    def selection(self) -> list[dict]:
        return [self.take(u["index"], u["selected"]) if u["selected"] else None for u in self.units]

    def summary(self) -> list[dict]:
        rows = []
        for u in self.units:
            for t in u["takes"]:
                i = t["inspection"] or {}
                rows.append({"unit": u["index"], "take": t["id"], "seed": t["seed"], "status": t["status"],
                             "selected": u["selected"] == t["id"], "errors": i.get("errors"), "wer": i.get("wer"),
                             "low_confidence": i.get("low_confidence"), "detail": i.get("detail", "")})
        return rows
