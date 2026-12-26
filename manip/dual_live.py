"""Run fresh speech + Qwen + PiPER episodes in a separate evidence directory."""

import argparse
import asyncio
import json
import os
import traceback
from pathlib import Path

import audit
import record
from dual_view import MOUNTS

BASE = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual"))


async def run(destination, keys):
    destination.mkdir(parents=True, exist_ok=False)
    report = []
    audit.ROOT = destination
    for key in keys:
        try:
            await record.episode(key, dual=True, root=destination)
            row = audit.audit(key)
            row["passed"] = True
            print(key, "AUDIT PASS", row["actions"], flush=True)
        except Exception as exc:  # noqa: BLE001 - retain every failed trial in the report
            row = {"run": key, "passed": False, "error": str(exc)}
            traceback.print_exc()
        report.append(row)
        (destination / "audit.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return all(row["passed"] for row in report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--right-cm", type=int, choices=(20, 30, 40), default=30)
    args = parser.parse_args()
    label = args.label
    if not label.isalnum():
        raise ValueError("Name a new alphanumeric experiment")
    cases = args.cases or list(record.WHEN)
    if any(key not in record.WHEN for key in cases) or len(set(cases)) != len(cases):
        raise ValueError("Provide unique episode IDs")
    MOUNTS["global"] = ((0, -args.right_cm / 100, 0.50), *MOUNTS["global"][1:])
    raise SystemExit(0 if asyncio.run(run(BASE / label, cases)) else 1)
