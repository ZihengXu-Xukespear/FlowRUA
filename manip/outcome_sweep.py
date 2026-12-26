"""Physical terminal audit for the paired interruption replay.

Recorded decisions and timings are reused. Unsupported retargets follow the
existing controller's rejection; the last actuator targets are held for a
settling interval so that terminal physical state can still be inspected.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np

from audit import EXPECTED, longest
from bench import PADS, Bench
from interruption_sweep import MODES, ROOT, STOPS
from policy import Plan

DT = 0.02


def sample(b, p):
    return {
        "phase": p.phase,
        "item": p.item,
        "dest": p.dest,
        "red": b.xyz("red"),
        "white": b.xyz("white") if "white" in b.objects else np.zeros(3),
        "fingers": np.array([b.forces.get(k, np.zeros(2)) for k in ("red", "white")]),
        "table": np.array([b.support.get(k, False) for k in ("red", "white")]),
        "stack": b.stack,
        "button": b.travel,
        "push": b.btn_force,
        "tip": b.tip(),
        "table_hit": b.table_hit,
    }


def physical_audit(rows, key, *, moves=None, label=None):
    """Use the thresholds in audit.py, including all special task checks."""
    n = len(rows)
    fields = {name: np.array([r[name] for r in rows]) for name in rows[0]}
    d = fields
    if d["table_hit"].any():
        return False, "table_hit"
    prior = 0
    if moves is None:
        moves = EXPECTED[key][1]
    if label is None:
        label = EXPECTED[key][0][-1]
    for item, dest in moves:
        if item == "button":
            continue
        j = 0 if item == "red" else 1
        retreat = np.flatnonzero(
            (d["phase"] == "retreat") & (d["item"] == item)
            & (d["dest"] == dest) & (np.arange(n) >= prior)
        )
        if len(retreat) < 15:
            return False, "missing_retreat_" + item + "_" + dest
        idx = retreat[-15:]
        end = int(retreat[-1])
        lifted = (
            (np.arange(n) >= prior) & (np.arange(n) < retreat[0])
            & (d["item"] == item)
            & np.isin(d["phase"], ["lift", "transfer", "inspect", "scanning", "lower"])
            & (d["fingers"][:, j].min(axis=1) > 0.01)
            & ~d["table"][:, j] & (d[item][:, 2] > 0.10)
        )
        if longest(lifted) * DT < 0.10:
            return False, "no_sustained_lift_" + item
        if d["fingers"][idx, j].max() >= 0.01:
            return False, "not_released_" + item
        if dest == "STACK":
            dz = d["red"][idx, 2] - d["white"][idx, 2]
            if not d["stack"][idx].all() or not np.all((dz > 0.035) & (dz < 0.045)):
                return False, "stack_contact_or_height"
            error = np.linalg.norm(d["red"][idx, :2] - d["white"][idx, :2], axis=1).max()
        else:
            if not d["table"][idx, j].all():
                return False, "no_table_support_" + item
            error = np.linalg.norm(d[item][idx, :2] - PADS[dest], axis=1).max()
        if error >= 0.015 or np.linalg.norm(d["tip"][end] - d[item][end]) <= 0.07:
            return False, "placement_or_retreat_" + item
        prior = end + 1
    if label.startswith("INSPECT "):
        scan = (
            (d["phase"] == "scanning") & (d["fingers"][:, 0].min(axis=1) > 0.01)
            & ~d["table"][:, 0] & (d["red"][:, 2] > 0.15)
            & (np.linalg.norm(d["red"][:, :2] - PADS["GREEN"], axis=1) < 0.015)
        )
        if longest(scan) * DT < 1.2:
            return False, "inspection_duration"
    if label == "STACK" and not d["stack"][-25:].all():
        return False, "unstable_stack"
    if label.endswith(" PRESS"):
        pressed = (d["phase"] == "press") & (d["push"] > 0.1) & (d["button"] >= 0.006)
        if not pressed.any() or abs(d["button"][-1]) >= 0.001 or d["push"][-1] >= 0.01:
            return False, "button_press_or_reset"
    return True, "physical_checks_passed"


def run(key, phase, age, mode):
    m = json.loads((ROOT / "runs" / key / "events.json").read_text(encoding="utf-8"))
    ta = next(e["tick"] for e in m["asr"] if e["type"] == "final" and e["id"] == 2) - m["interrupt"]
    tb = m["turns"][1]["received"] - m["interrupt"]
    delay = dict(zip(MODES, (0, ta, tb), strict=True))[mode]
    b = Bench(key)
    p = Plan(b)
    rows = []

    def step(paused=False):
        rows.append(sample(b, p))
        p.step(paused=paused)

    for _ in range(m["turns"][0]["received"]):
        step()
    p.accept(m["turns"][0]["raw"])
    while p.phase != phase or p.age != age:
        if p.done or b.ticks > 1300:
            raise RuntimeError(f"unreachable {key} {phase} {age}")
        step()
    for tick in range(tb):
        step(paused=tick >= delay)
    accepted = True
    try:
        p.accept(m["turns"][1]["raw"])
    except ValueError:
        accepted = False
    if accepted:
        for _ in range(1500):
            step()
            if p.done:
                break
        complete = p.done
    else:
        complete = False
    # The original controller holds its last targets during a pause.
    for _ in range(50):
        step(paused=True)
    success, reason = physical_audit(rows, key)
    return {
        "case": key, "trigger": phase, "phase_tick": age, "gate": mode,
        "accepted": int(accepted), "controller_done": int(complete),
        "physical_success": int(success), "reason": reason,
    }


def main():
    out = Path(os.environ.get("FLOWRUA_EVAL_DIR", ROOT.parent / "out" / "evaluation"))
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for key in ("01", "02", "03", "04", "05"):
        for phase, ages in STOPS.items():
            for age in ages:
                for mode in MODES:
                    results.append(run(key, phase, age, mode))
        print(key, len(results), flush=True)
        with (out / "outcomes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    summary = {
        "scope": "Recorded decision replay, physical terminal audit; no new ASR or model calls",
        "checks": "Thresholds from audit.py; unsupported retargets hold last targets for 1 s",
        "modes": {},
    }
    for mode in MODES:
        group = [r for r in results if r["gate"] == mode]
        summary["modes"][mode] = {
            "n": len(group),
            **{k: sum(r[k] for r in group) for k in ("accepted", "controller_done", "physical_success")},
            "by_case": {
                k: {"n": len(g := [r for r in group if r["case"] == k]),
                    "physical_success": sum(r["physical_success"] for r in g)}
                for k in ("01", "02", "03", "04", "05")
            },
            "reasons": {k: sum(r["reason"] == k for r in group)
                        for k in sorted({r["reason"] for r in group})},
        }
    assert len(results) == 135
    (out / "outcomes.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
