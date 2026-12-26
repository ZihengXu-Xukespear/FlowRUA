"""Paired, scripted tests on all 15 Reach Target seeds, including failures."""

import argparse
import json
from pathlib import Path

from duplex import run
from reach import HERE


def evaluate(out):
    trials = []
    for seed in range(15):
        pair = {"blue": seed, "orange": (seed + 1) % 15}
        result = run(out / f"pair-{seed:02d}", goals=pair, verbose=False)
        old, new = result["turns"]
        trials.append(
            {
                "start": seed,
                "redirect": pair["orange"],
                "interrupted_before_arrival": not old["reached"],
                "early_dispatch": all(c["before_close"] for c in result["commands"]),
                "control_steps_while_paused": result["pause_control_steps"],
                "stale_chunks_rejected": result["rejected_late_chunks"],
                "correct_new_command": new["correct_color"],
                "reached": new["reached"],
                "new_goal_steps": new["steps"],
                "new_goal_final_mm": new["error_mm"],
            }
        )
    protocol_ok = sum(
        t["interrupted_before_arrival"]
        and t["early_dispatch"]
        and t["control_steps_while_paused"] == 0
        and t["stale_chunks_rejected"] == 1
        and t["correct_new_command"]
        for t in trials
    )
    summary = {
        "source": "scripted XML, PPO, simulated target coordinates",
        "cases": len(trials),
        "protocol_pass": protocol_ok,
        "goal_success": sum(t["reached"] for t in trials),
    }
    print(json.dumps(summary))
    (out / "summary.json").write_text(
        json.dumps({**summary, "trials": trials}, indent=2), encoding="utf-8"
    )
    if protocol_ok != len(trials):
        raise RuntimeError("streaming invariant failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results" / "redirect")
    evaluate(parser.parse_args().out)
