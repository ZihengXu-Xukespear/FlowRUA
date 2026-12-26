"""Paired replay of recorded decisions at nine points per task. No ASR or model resampling."""

import csv
import json
import os
import statistics
from pathlib import Path

import numpy as np
from bench import Bench
from policy import Plan

ROOT = Path(__file__).resolve().parent
STOPS = {"close": (26, 28, 30), "lift": (12, 22, 32), "transfer": (12, 20, 28)}
MODES = ("onset", "transcript", "answer")


def paired(key, phase, age):
    m = json.loads((ROOT / "runs" / key / "events.json").read_text())
    goal = m["turns"][0]["raw"]
    t0 = m["interrupt"]
    ta = next(e["tick"] for e in m["asr"] if e["type"] == "final" and e["id"] == 2) - t0
    tb = m["turns"][1]["received"] - t0
    for mode, delay in zip(MODES, [0, ta, tb], strict=True):
        b = Bench(key)
        p = Plan(b)
        for _ in range(m["turns"][0]["received"]):
            b.advance()
        p.accept(goal)
        while p.phase != phase or p.age != age:
            if p.done or b.ticks > 1300:
                raise RuntimeError((key, phase, age, "unreachable"))
            p.step()
        tick = b.ticks
        start = b.xyz()
        initial = min(b.forces["red"]) > 0.01
        distance = 0.0
        last = start.copy()
        released = False
        arm_updates = 0
        for n in range(tb):
            if n < delay and not p.done:
                arm_updates += 1
            p.step(paused=n >= delay)
            pos = b.xyz()
            distance += np.linalg.norm(pos - last)
            last = pos
            if p.phase in ("release", "retreat", "done"):
                released = True
        both = min(b.forces["red"]) > 0.01
        yield {
            "case": key,
            "trigger": phase,
            "phase_tick": age,
            "onset_tick": tick,
            "gate": mode,
            "to_asr_ms": ta * 20,
            "to_answer_ms": tb * 20,
            "old_updates": arm_updates,
            "path_mm": round(float(distance * 1000), 3),
            "net_mm": round(float(np.linalg.norm(last - start) * 1000), 3),
            "contact_at_onset": int(initial),
            "contact_at_answer": int(both),
            "release_started": int(released),
        }


if __name__ == "__main__":
    out = Path(os.environ.get("FLOWRUA_EVAL_DIR", ROOT.parent / "out" / "evaluation"))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ("01", "02", "03", "04", "05"):
        for phase, ages in STOPS.items():
            for offset in ages:
                rows.extend(paired(case, phase, offset))
        print(case, len(rows), flush=True)
        with (out / "paired.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary = {}
    assert len(rows) == 135
    for mode in MODES:
        subset = [r for r in rows if r["gate"] == mode]
        summary[mode] = {
            "n": len(subset),
            **{
                "median_" + k: statistics.median(r[k] for r in subset)
                for k in [
                    "old_updates",
                    "path_mm",
                    "net_mm",
                    "to_asr_ms",
                    "to_answer_ms",
                ]
            },
            **{
                k: sum(r[k] for r in subset)
                for k in ["contact_at_onset", "contact_at_answer", "release_started"]
            },
        }
    print(summary)
    (out / "paired.json").write_text(json.dumps(summary, indent=2))
