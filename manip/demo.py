"""Replay recorded intent changes through the live MuJoCo contact controller.

This demo integrates the simulation from reset. It does not load recorded robot
poses, call a model, open a microphone, or connect to a physical robot.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

from bench import Bench
from outcome_sweep import physical_audit, sample
from policy import Plan

ROOT = Path(__file__).resolve().parent
CASES = ("01", "02", "03", "04", "05")


def run(case, viewer=False):
    """Use the recorded speech onset and accepted plans on a fresh simulation."""
    events = json.loads((ROOT / "runs" / case / "events.json").read_text("utf-8"))
    turns = [turn for turn in events["turns"] if not turn.get("rejected")]
    if len(turns) != 2:
        raise ValueError(f"Case {case} must have exactly two accepted plans")
    first, revised = turns
    onset = events["interrupt"]
    if not 0 <= first["received"] < onset < revised["received"]:
        raise ValueError(f"Case {case} has invalid event ordering")

    bench = Bench(case)
    plan = Plan(bench)
    rows = []
    if viewer:
        import mujoco.viewer

        window = mujoco.viewer.launch_passive(bench.model, bench.data)
    else:
        window = nullcontext()

    print(f"\nCase {case} · recorded intent replay", flush=True)
    print(f"  Initial: {first['raw']}  →  revised: {revised['raw']}", flush=True)
    phase = None
    finished = None
    with window as display:
        deadline = time.monotonic()
        for tick in range(revised["received"] + 1800):
            if viewer and not display.is_running():
                return False
            if tick == first["received"]:
                plan.accept(first["raw"])
            if tick == onset:
                print(f"  {tick * 0.02:6.2f}s  Speech onset · hold current targets", flush=True)
            if tick == revised["received"]:
                plan.accept(revised["raw"])
                print(f"  {tick * 0.02:6.2f}s  Revised plan accepted", flush=True)
            paused = onset <= tick < revised["received"]
            if plan.phase != phase:
                phase = plan.phase
                print(f"  {tick * 0.02:6.2f}s  {phase} · {plan.item} → {plan.dest}", flush=True)
            rows.append(sample(bench, plan))
            if plan.done and finished is None:
                finished = tick
            if finished is not None and tick - finished >= 75:
                break
            plan.step(paused=paused)
            if viewer:
                display.sync()
                deadline += 0.02
                time.sleep(max(0, deadline - time.monotonic()))
        else:
            raise RuntimeError(f"Case {case} exceeded the simulation step limit")

    success, reason = physical_audit(rows, case)
    print(f"  Physical audit: {'PASS' if success else 'FAIL'} · {reason}", flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="03",
                        help="Recorded task to replay (default: 03, stack)")
    parser.add_argument("--viewer", action="store_true",
                        help="Show the MuJoCo viewer at real-time speed")
    args = parser.parse_args()
    cases = CASES if args.case == "all" else (args.case,)
    results = [run(case, args.viewer) for case in cases]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
