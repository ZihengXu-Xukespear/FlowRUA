"""Exercise every exposed label on each bench and score the actual contacts."""

import argparse
import json
import os
from pathlib import Path

from bench import Bench
from outcome_sweep import physical_audit, sample
from policy import Plan, legal_labels, safe_plan

# Frozen preflight list. Keep unsupported and subsequently blocked calls visible.
PRESETS = {
    "01": ["BLUE", "YELLOW", "GREEN", "INSPECT BLUE", "INSPECT YELLOW"],
    "02": ["BLUE", "YELLOW", "GREEN", "INSPECT BLUE", "INSPECT YELLOW"],
    "03": ["BLUE", "YELLOW", "GREEN", "INSPECT BLUE", "INSPECT YELLOW", "STACK"],
    "04": [
        "BLUE",
        "YELLOW",
        "GREEN",
        "INSPECT BLUE",
        "INSPECT YELLOW",
        "STACK",
        "SWAP",
    ],
    "05": ["BLUE", "YELLOW", "YELLOW PRESS", "BLUE PRESS"],
}


def evaluate(key, action):
    b = Bench(key, dual=True)
    p = Plan(b)
    out = {
        "key": key,
        "action": action,
        "exposed": action in legal_labels(b),
        "accepted": False,
        "passed": False,
    }
    rows = []
    try:
        p.accept(action)
        out["accepted"] = True
        moves = safe_plan(action, b)
        for _ in range(2300):
            rows.append(sample(b, p))
            if p.done:
                break
            p.step()
        if not p.done:
            raise RuntimeError("episode_timeout")
        for _ in range(50):
            p.step()
            rows.append(sample(b, p))
        passed, reason = physical_audit(rows, key, moves=moves, label=action)
        out.update(passed=bool(passed), reason=reason)
    except (RuntimeError, ValueError) as exc:
        out.update(reason=str(exc).split(",")[0][:100], error=type(exc).__name__)
    out.update(
        ticks=b.ticks,
        phase=p.phase,
        sequence=[step[1] for step in p.history],
        finger_table_contact=any(r["table_hit"] for r in rows),
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["before", "after"])
    cfg = parser.parse_args()
    out = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual")) / ("matrix_" + cfg.name + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, actions in PRESETS.items():
        for action in actions:
            row = evaluate(key, action)
            rows.append(row)
            print(key, action, row["passed"], row["reason"], row["phase"], flush=True)
            out.write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(
        "exposed",
        sum(r["exposed"] for r in rows),
        "accepted",
        sum(r["accepted"] for r in rows),
        "passed",
        sum(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    main()
