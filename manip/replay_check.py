"""Re-integrate closed-loop actions from reset. Never set the pose from the recorded trajectory."""

import json
from pathlib import Path

import numpy as np

from audit import audit, ROOT
from bench import Bench
from policy import Plan

HERE = Path(__file__).resolve().parent


def replay(key):
    report = audit(key)
    root = ROOT / key
    meta = json.loads((root / "events.json").read_text())
    trace = dict(np.load(root / "trace.npz", allow_pickle=False))
    changes = {x["received"]: x["raw"] for x in meta["turns"] if not x.get("rejected")}
    b = Bench(key)
    p = Plan(b)
    worst = 0.0
    for i, reference in enumerate(trace["qpos"]):
        if i in changes:
            p.accept(changes[i])
        error = float(np.max(np.abs(b.data.qpos - reference)))
        worst = max(error, worst)
        if error > 1e-7 or p.phase != trace["phase"][i]:
            raise AssertionError(f"{key} diverged at tick {i}, error {error}")
        paused = meta["interrupt"] <= i < max(changes)
        assert bool(trace["paused"][i]) == paused
        p.step(paused)
    assert p.done
    report["replay_max_qpos_delta"] = worst
    print(
        key, "PASS", len(trace["qpos"]), "control frames. Max delta", worst, flush=True
    )
    return report


if __name__ == "__main__":
    results = [replay(f"{i:02d}") for i in range(1, 6)]
    (HERE / "verified.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
