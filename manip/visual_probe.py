"""Paired, RGB-only counterfactuals. No action is sent to the simulator."""

import argparse
import asyncio
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from bench import COLORS, Bench
from dual_view import DualView
from planner import Brain
from movie import ft

ROOT = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual"))
QUESTIONS = {
    "global": "In the left image, which colored pad is directly underneath the WHITE cube? Choose GREEN, BLUE or YELLOW.",
    "wrist": "In the right image, what color is the cube held between the gripper fingers? Choose BLUE, RED or YELLOW.",
}


class VisionProbe(Brain):
    instructions = (
        "Inspect the simulated PiPER images only. Report the visible color using "
        "with exactly one uppercase color from the question. Do not use a desktop action."
    )


def render_pair(view, data):
    pair = view.capture(data)
    img = Image.new("RGB", (800, 500), (11, 24, 38))
    draw = ImageDraw.Draw(img)
    for i, (name, frame) in enumerate(
        [("GLOBAL", pair.global_frame), ("WRIST", pair.wrist_frame)]
    ):
        img.paste(Image.fromarray(frame.rgb).resize((400, 300)), (i * 400, 100))
        draw.text(
            (i * 400 + 18, 62),
            name,
            fill=(223, 240, 248),
            font=ft(20, "b"),
        )
    return img


async def run(source, out):
    out.mkdir(exist_ok=False)
    report = []
    for role, key in [
        ("global", "03"),
        ("wrist", "03"),
        ("global", "04"),
        ("wrist", "04"),
    ]:
        folder = ROOT / source / key
        meta = json.loads((folder / "events.json").read_text())
        tick = 0 if role == "global" else meta["interrupt"]
        b = Bench(key, dual=True)
        view = DualView(b.model)
        try:
            with np.load(folder / "trace.npz") as traj:
                b.data.qpos[:] = traj["qpos"][tick]
            mj.mj_forward(b.model, b.data)
            initial = b.model.geom_rgba.copy()
            palette = (
                ("GREEN", "BLUE", "YELLOW")
                if role == "global"
                else ("BLUE", "RED", "YELLOW")
            )
            for color in palette:
                b.model.geom_rgba[:] = initial
                if role == "global":
                    # Change only pad paint. Keep cube positions and camera poses fixed.
                    under = "GREEN" if key == "03" else "BLUE"
                    for i in range(3):
                        a = b.model.geom(f"{under}_{i}").id
                        c = b.model.geom(f"{color}_{i}").id
                        b.model.geom_rgba[[a, c]] = initial[[c, a]]
                elif color != "RED":
                    b.model.geom_rgba[b.model.geom("red_geom").id] = COLORS[color]
                img = render_pair(view, b.data)
                entry = {
                    "role": role,
                    "key": key,
                    "tick": tick,
                    "expected": color,
                    "question": QUESTIONS[role],
                }
                try:
                    async with VisionProbe() as session:
                        answer = await session.ask(
                            QUESTIONS[role], "Left: global. Right: wrist.", img
                        )
                        jpg = f"{key}-{role}-{color}.jpg"
                        (out / jpg).write_bytes(session.jpg)
                        entry.update(
                            file=jpg,
                            actual=answer["raw"],
                            hash=answer["jpeg_sha256"],
                            seconds=answer["seconds"],
                            correct=answer["raw"].strip().upper() == color,
                        )
                except Exception as exc:  # noqa: BLE001 - retain every failed trial in the report
                    entry.update(error=str(exc)[:100], correct=False)
                report.append(entry)
                print(
                    key,
                    role,
                    color,
                    entry.get("actual"),
                    entry.get("error", ""),
                    flush=True,
                )
                (out / "report.json").write_text(
                    json.dumps(report, indent=2), encoding="utf8"
                )
        finally:
            view.close()
    print("Correct", sum(x["correct"] for x in report), "/", len(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="base30")
    parser.add_argument("--out", default="visual30")
    args = parser.parse_args()
    asyncio.run(run(args.source, ROOT / args.out))
