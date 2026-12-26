"""Simulation only. Bridge PyRUA's streaming parser and steering gate to PiPER.

The only accepted language is robo.reach("blue") or robo.reach("orange").
No Python from an LLM is evaluated. The fixed target coordinates are supplied
by the reach simulator, not inferred by a segmentation model.
"""

import argparse
import ast
import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
# The main project vendors the Apache-2.0 parser and steering modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vendor"))
from pyrualean.skydive.reflex import SteeringChannel
from pyrualean.skydive.safety import ReleaseGate
from pyrualean.skydive.stream_parser import StatementChunk, StreamingToolCallParser

from reach import HERE, STEPS, THRESHOLD_M, Reach

BEGIN = "<tool_call>\n<function=python>\n<parameter=code>\n"
END = "</parameter>\n</function>\n</tool_call>"
GOALS = {"blue": 2, "orange": 3}
FIXTURES = HERE / "observations"


def decode(code):
    """Accept one literal reach operation only."""
    try:
        expr = ast.parse(code.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError("invalid statement") from exc
    match expr:
        case ast.Call(
            func=ast.Attribute(value=ast.Name(id="robo"), attr="reach"),
            args=[ast.Constant(value=str(color))],
            keywords=[],
        ) if color in GOALS:
            return color
    raise ValueError("rejected non-allowlisted command")


class Bridge:
    def __init__(self):
        self.env = Reach()
        self.targets = {key: self.env.sample(seed) for key, seed in GOALS.items()}
        self.gate = ReleaseGate()
        self.channel = SteeringChannel(self.gate)
        self.epoch = self.steps = self.rejected = 0
        self.active = None
        self.parser = StreamingToolCallParser()
        self.accepted = []

    def feed(self, epoch, delta):
        if (
            epoch != self.epoch
            or self.gate.hazard_active
            or self.channel.preempt_flag.is_set()
        ):
            self.rejected += 1
            return
        for event in self.parser.feed(delta):
            if isinstance(event, StatementChunk):
                if self.active is not None:
                    raise ValueError("one reach per turn")
                self.active = decode(event.code)
                self.accepted.append(
                    {
                        "epoch": epoch,
                        "step": self.steps,
                        "color": self.active,
                        "before_close": "</tool_call>" not in self.parser.raw_text,
                    }
                )

    def tick(self):
        # No new control or physics integration while the simulation is paused.
        if (
            self.gate.hazard_active
            or self.channel.preempt_flag.is_set()
            or self.active is None
        ):
            return None
        error = self.env.step(self.targets[self.active])
        self.steps += 1
        return error

    def redirect(self, message):
        self.channel.push_steering(message)
        self.active = None
        self.epoch += 1
        self.parser = StreamingToolCallParser()
        return self.channel.drain()[-1].message


def fixture(color):
    text = BEGIN + f'robo.reach("{color}")\n' + END
    for i in range(0, len(text), 4):
        yield text[i : i + 4]


def sse(port, model, image, instruction, stop):
    if model != "PyRUA-Coder-1.0":
        raise ValueError("Only PyRUA-Coder-1.0 may be used for live requests")
    system = (
        "You select a simulated robot target. Identify its color from the image. "
        "Reply with exactly this XML and no prose, replacing COLOR by blue or orange.\n"
        + BEGIN
        + 'robo.reach("COLOR")\n'
        + END
    )
    data = base64.b64encode(image.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "tools": [
            {"type": "function", "function": {
                "name": "python", "description": "Emit a code statement.",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                               "required": ["code"]},
            }},
            {"type": "function", "function": {
                "name": "finish", "description": "Finish the episode.",
                "parameters": {"type": "object", "properties": {}},
            }},
        ],
        "separate_reasoning": False,
        "max_tokens": 120,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + data},
                    },
                    {"type": "text", "text": instruction},
                ],
            },
        ],
    }
    with (
        httpx.Client(timeout=65, trust_env=False) as client,
        client.stream(
            "POST",
            f"http://127.0.0.1:{port}/v1/chat/completions",
            headers=({"Authorization": "Bearer " + os.environ["FLOWRUA_REACH_API_KEY"]}
                     if os.environ.get("FLOWRUA_REACH_API_KEY") else {}),
            json=body,
        ) as response,
    ):
        response.raise_for_status()
        for line in response.iter_lines():
            if stop.is_set() or line == "data: [DONE]":
                return
            if line.startswith("data:"):
                choices = json.loads(line[5:]).get("choices", [])
                if choices and (delta := choices[0]["delta"].get("content")):
                    yield delta


def stream_turn(bridge, source, stop, budget, record):
    """A reader streams tokens concurrently with simulation ticks on the main thread."""
    epoch = bridge.epoch
    inbox = queue.Queue()
    started = time.perf_counter()

    def read():
        try:
            for token in source:
                if stop.is_set():
                    break
                inbox.put(token)
        except (
            httpx.HTTPError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            inbox.put(exc)
        finally:
            inbox.put(None)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    count = 0
    error = None
    first_action_s = None
    ended = False
    try:
        while count < budget:
            if not ended:
                try:
                    delta = inbox.get(timeout=75 if bridge.active is None else 0)
                except queue.Empty:
                    if bridge.active is None:
                        raise TimeoutError("no command received") from None
                else:
                    if isinstance(delta, Exception):
                        raise delta
                    if delta is None:
                        ended = True
                        if bridge.active is None:
                            raise ValueError(
                                "stream ended without a valid reach command"
                            )
                    else:
                        bridge.feed(epoch, delta)
            if bridge.active is None:
                continue
            if first_action_s is None:
                first_action_s = time.perf_counter() - started
            error = bridge.tick()
            if error is None:
                raise RuntimeError("unexpected pause")
            count += 1
            record(bridge)
            if error < THRESHOLD_M:
                break
    finally:
        stop.set()
        worker.join(timeout=1)
    return {
        "epoch": epoch,
        "color": bridge.active,
        "steps": count,
        "first_action_s": first_action_s,
        "error_mm": error * 1000,
        "reached": error < THRESHOLD_M,
        "stream_drained": ended,
        "raw": bridge.parser.raw_text,
    }


def run(
    out: Path,
    port=None,
    model="PyRUA-Coder-1.0",
    *,
    goals=None,
    verbose=True,
):
    if goals is not None and port:
        raise ValueError("saved camera frames are fixed to the demo target seeds")
    goals = GOALS if goals is None else goals
    bridge = Bridge()
    bridge.targets = {key: bridge.env.sample(seed) for key, seed in goals.items()}
    out.mkdir(exist_ok=True, parents=True)
    turns = []
    pause_count = 0
    for idx, (goal, instruction) in enumerate(
        [
            ("blue", "Reach the sphere."),
            ("orange", "Change target now. Reach the cube instead."),
        ]
    ):
        if idx:
            bridge.channel.push_safety_stop("simulated pause")
            before = bridge.steps
            for _ in range(10):
                if bridge.tick() is not None:
                    raise RuntimeError("pause gate released unexpectedly")
            pause_count = bridge.steps - before
            bridge.channel.clear_safety_stop()
            old_epoch = bridge.epoch
            instruction = bridge.redirect(instruction)
            # Inject a late complete statement from the abandoned turn.
            bridge.feed(old_epoch, "".join(fixture("blue")))
            if bridge.active is not None:
                raise RuntimeError("old command survived redirection")
        stop = threading.Event()
        if port:
            pose = np.loadtxt(FIXTURES / f"{idx}.txt")
            if not np.allclose(bridge.env.data.qpos, pose, atol=1e-4, rtol=0):
                raise ValueError(
                    "simulation pose differs from the saved camera frame"
                )
            source = sse(port, model, FIXTURES / f"{idx}.png", instruction, stop)
        else:
            source = fixture(goal)
        turn = stream_turn(
            bridge,
            source,
            stop,
            100 if idx == 0 else STEPS,
            lambda b: None,
        )
        turn.update(request=instruction, correct_color=turn["color"] == goal)
        turns.append(turn)
        if not turn["correct_color"]:
            break
    report = {
        "source": model if port else "scripted XML replay",
        "turns": turns,
        "commands": bridge.accepted,
        "pause_control_steps": pause_count,
        "rejected_late_chunks": bridge.rejected,
        "target_seeds": goals,
        "success": len(turns) == 2
        and all(t["correct_color"] for t in turns)
        and turns[-1]["reached"]
        and pause_count == 0
        and bridge.rejected == 1,
    }
    (out / "duplex.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument(
        "--port",
        type=int,
        help="local authenticated PyRUA-Coder 1.0 port, otherwise XML replay",
    )
    parser.add_argument(
        "--model", choices=("PyRUA-Coder-1.0",), default="PyRUA-Coder-1.0"
    )
    args = parser.parse_args()
    raise SystemExit(
        0 if run(args.out, args.port, args.model)["success"] else 1
    )
