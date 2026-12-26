"""Exercise real in-flight cancellation and sensor fault handling on simulated frames."""

import asyncio
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from bench import Bench
from dual_rgbd import pair_frames, pair_targets
from proposals import PreviewBrain, Turns
from station import observation_pair

from dual_view import DualView

ROOT = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual")) / "base30"
CASES = [
    ("Deliver the red block to blue.", "Wait, use the yellow pad instead.", "YELLOW"),
    ("抓起红块。", "先别动，保持原位。", "HOLD"),
    ("Stack the blocks.", "Cancel this task.", "CANCEL"),
    ("把红块放到黄色垫子上。", "改成叠在白色方块上。", "STACK"),
]


def sensor_faults(pair):
    a, b = pair.global_frame, pair.wrist_frame
    rejects = {}
    for fault, frame in {
        "stale": replace(b, monotonic=b.monotonic - 0.6),
        "serial": replace(b, serial=a.serial),
        "depth": replace(b, depth_m=np.zeros_like(b.depth_m)),
        "skew": replace(
            b,
            color_timestamp_ms=b.color_timestamp_ms - 120,
            depth_timestamp_ms=b.depth_timestamp_ms - 120,
        ),
        "color_depth": replace(b, color_timestamp_ms=b.color_timestamp_ms - 120),
        "private_clock": replace(
            b,
            color_timestamp_domain="hardware_clock",
            depth_timestamp_domain="hardware_clock",
        ),
    }.items():
        try:
            candidate = pair_frames(
                a, frame, "sim-global", "sim-wrist", time.monotonic()
            )
            observation_pair(candidate, ([], []))
        except ValueError as e:
            rejects[fault] = str(e)
        else:
            raise AssertionError(fault)
    return rejects


async def run():
    b = Bench("03", dual=True)
    v = DualView(b.model)
    with np.load(ROOT / "03" / "trace.npz") as trace:
        tick = json.loads((ROOT / "03" / "events.json").read_text())["interrupt"]
        b.data.qpos[:] = trace["qpos"][tick]
    mj.mj_forward(b.model, b.data)
    report = {"sensor_rejections": sensor_faults(v.capture(b.data)), "cases": []}
    out = ROOT / "supersede.json"
    original_ask = PreviewBrain.ask
    try:
        for old, new, wanted in CASES:
            launched = asyncio.Event()
            sends = []

            async def traced(self, instruction, state, image, sends=sends, launched=launched):
                sends.append(time.monotonic())
                launched.set()
                return await original_ask(self, instruction, state, image)

            PreviewBrain.ask = traced
            turns = Turns()

            def submit(ident, command, turns=turns):
                pair = v.capture(b.data)
                img, desc = observation_pair(pair, pair_targets(pair))
                ev = {"id": ident, "type": "final", "text": command}
                assert not turns.submit({**ev, "type": "partial"}, img, desc)
                assert turns.submit(ev, img, desc)
                assert not turns.submit(ev, img, desc)

            turns.onset(1)
            submit(1, old)
            first = turns.job
            await asyncio.wait_for(launched.wait(), 6)
            await asyncio.sleep(0.12)
            in_flight = not first.done()
            turns.onset(2)
            assert not turns.submit({"id": 1, "type": "final", "text": old}, None, "")
            assert turns.poll() is None
            submit(2, new)
            await asyncio.gather(first, return_exceptions=True)
            async with asyncio.timeout(8):
                while (answer := turns.poll()) is None:
                    await asyncio.sleep(0.01)
            assert turns.poll() is None
            row = {
                "first": old,
                "replacement": new,
                "expected": wanted,
                "actual": answer[0],
                "old_request_inflight": in_flight,
                "cancelled": first.cancelled(),
                "sent": len(sends),
                "second_response_s": answer[1],
                "correct": bool(
                    in_flight
                    and first.cancelled()
                    and len(sends) == 2
                    and answer[0] == wanted
                ),
            }
            report["cases"].append(row)
            out.write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
            )
            print(wanted, answer[0], row["correct"], flush=True)
    finally:
        PreviewBrain.ask = original_ask
        v.close()


if __name__ == "__main__":
    asyncio.run(run())
