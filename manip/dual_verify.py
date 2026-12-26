"""Reintegrate all simulation actions and verify camera geometry and the sent JPEGs."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

import audit
from bench import Bench
from dual_view import MOUNTS
from policy import Plan

BASE = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual"))


def verify(side_cm):
    root = BASE / f"base{side_cm}"
    audit.ROOT = root
    MOUNTS["global"] = ((0, -side_cm / 100, 0.50), *MOUNTS["global"][1:])
    rows = []
    sent = []
    loops = []
    onset_to_action = []
    for key in audit.EXPECTED:
        row = audit.audit(key)
        folder = root / key
        log = json.loads((folder / "events.json").read_text())
        with np.load(folder / "trace.npz") as trace:
            q = trace["qpos"]
            pause = trace["paused"]
            ticks = trace["phase"]
            ctrl = trace["control"]
            loops.extend(trace["lag"].tolist())
        actions = {}
        b = Bench(key, dual=True)
        p = Plan(b)
        for turn in log["turns"]:
            assert "Two RGB-D views" in turn["prompt"]
            assert turn["cameras"]["skew_s"] == 0
            assert "GLOBAL:" in turn["prompt"] and "WRIST:" in turn["prompt"]
            sent.append(turn["seconds"])
            if not turn.get("rejected"):
                actions[turn["received"]] = turn
                jpg = folder / f"turn{turn['id']}.jpg"
                assert (
                    hashlib.sha256(jpg.read_bytes()).hexdigest() == turn["jpeg_sha256"]
                )
                with Image.open(jpg) as im:
                    assert im.size == (800, 500)
                if turn["id"] == 2:
                    onset_to_action.append((turn["received"] - log["interrupt"]) * 0.02)
        cut = log["interrupt"]
        assert np.allclose(ctrl[cut : max(actions)], ctrl[cut], atol=1e-12, rtol=0)
        snapshots = {
            round((t["cameras"]["sim_time_s"] - b.data.time) / 0.02): t
            for t in log["turns"]
        }
        assert min(snapshots) == 0
        assert len(snapshots) == 2
        worst = 0.0
        for i, position in enumerate(q):
            if i in snapshots:
                ext = snapshots[i]["cameras"]["extrinsics"]
                for role in ("global", "wrist"):
                    np.testing.assert_allclose(
                        b.data.cam(role).xpos, ext[role]["pos"], atol=1e-8
                    )
                    np.testing.assert_allclose(
                        b.data.cam(role).xmat.reshape(3, 3),
                        ext[role]["rotation"],
                        atol=1e-8,
                    )
            if i in actions:
                p.accept(actions[i]["raw"])
            worst = max(worst, float(np.max(np.abs(b.data.qpos - position))))
            assert p.phase == ticks[i] and bool(pause[i]) == (cut <= i < max(actions))
            p.step(paused=bool(pause[i]))
        assert p.done and worst < 1e-7
        row.update(
            samples=len(q),
            max_qpos_error=worst,
            sent_images=len(log["turns"]),
            rejected=sum(bool(t.get("rejected")) for t in log["turns"]),
            hold_s=onset_to_action[-1],
        )
        rows.append(row)
        print(
            key,
            "frames",
            len(q),
            "max delta",
            worst,
            "actions",
            row["actions"],
            flush=True,
        )
    report = {
        "global_position_m": MOUNTS["global"][0],
        "wrist_position_local_m": MOUNTS["wrist"][0],
        "episodes": len(rows),
        "calls": len(sent),
        "samples": len(loops),
        "mean_response_ms": round(statistics.mean(sent) * 1000, 2),
        "median_response_ms": round(statistics.median(sent) * 1000, 2),
        "worst_tick_lag_ms": round(max(loops) * 1000, 2),
        "late_over_20ms": sum(x > 0.02 for x in loops),
        "median_hold_s": statistics.median(onset_to_action),
        "runs": rows,
    }
    (root / "verified.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if k != "runs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cm", nargs="+", type=int, choices=[20, 30, 40])
    for cm in parser.parse_args().cm:
        verify(cm)
