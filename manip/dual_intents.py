"""Call the real observation-only intent path on simulated pairs. No hardware."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from bench import Bench
from dual_rgbd import pair_targets
from proposals import LABELS, Turns
from station import observation_pair
from brain import MODEL

from dual_view import DualView

ROOT = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual"))
# These are final-text probes. They do not measure microphone or ASR performance.
PROMPTS = [
    ("PICK_BLUE", "01", "Pick up the blue block.", "抓起蓝块。"),
    ("PICK_YELLOW", "02", "Pick up the yellow block.", "抓起黄块。"),
    (
        "BLUE",
        "01",
        "Deliver the red block to the blue pad.",
        "把红色方块放到蓝色垫子上。",
    ),
    ("YELLOW", "02", "Put the red block on the yellow pad.", "把红块放到黄色区域。"),
    (
        "GREEN",
        "01",
        "Take the red cube to the green pad.",
        "把红色方块移到绿色垫子上。",
    ),
    ("PICK", "02", "Pick up the red block.", "抓起红色方块。"),
    ("INSPECT", "02", "Pause for an inspection.", "停下来检查一下。"),
    (
        "STACK",
        "03",
        "Stack the red block on the white one.",
        "把红色方块叠在白色方块上。",
    ),
    (
        "SWAP",
        "04",
        "Swap the red block and the white block.",
        "把红色和白色方块的位置互换。",
    ),
    ("PRESS", "05", "Push the green button.", "按一下那个绿色按钮。"),
    ("HOLD", "03", "Wait. Stay right there.", "先别动，保持现在的位置。"),
    ("CANCEL", "04", "Cancel this task.", "取消正在执行的任务。"),
    ("UNKNOWN", "05", "What will the weather be tomorrow?", "今天天气怎么样？"),
]
assert {x[0] for x in PROMPTS} == set(LABELS)

PARAPHRASES = [
    (
        "INSPECT",
        "02",
        "Stop and examine the block before we continue.",
        "先停一下，看看方块有没有问题。",
    ),
    (
        "HOLD",
        "02",
        "Wait for me before doing anything else.",
        "先暂停，等我下一条指令。",
    ),
    ("CANCEL", "04", "Abandon the whole job.", "这项任务不用继续了，取消吧。"),
    (
        "UNKNOWN",
        "05",
        "Put it on the blue and yellow pads at the same time.",
        "红块同时放到蓝垫和黄垫上。",
    ),
    ("INSPECT", "02", "Hold still so I can check it.", "把它停在这里让我检查一下。"),
    ("HOLD", "04", "Freeze in place.", "原地保持不动。"),
]


async def check(out, prompts=PROMPTS):
    model = MODEL
    results = []
    for key in ("01", "02", "03", "04", "05"):
        b = Bench(key, dual=True)
        v = DualView(b.model)
        try:
            records = ROOT / "base30" / key
            meta = json.loads((records / "events.json").read_text())
            with np.load(records / "trace.npz", allow_pickle=False) as f:
                q = f["qpos"]
            for expect, k, english, chinese in prompts:
                if key != k:
                    continue
                idx = (
                    meta["interrupt"]
                    if expect in ("HOLD", "CANCEL", "STACK", "SWAP", "INSPECT", "PRESS")
                    else 0
                )
                b.data.qpos[:] = q[idx]
                mj.mj_forward(b.model, b.data)
                for lang, command in zip(("en", "zh"), (english, chinese), strict=True):
                    pair = v.capture(b.data)
                    image, description = observation_pair(pair, pair_targets(pair))
                    img = out / f"{key}-{idx}-{expect}.png"
                    image.save(img)
                    row = {
                        "model": model,
                        "scene": key,
                        "tick": idx,
                        "language": lang,
                        "prompt": command,
                        "expected": expect,
                        "image": img.name,
                        "image_sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
                    }
                    client = Turns()
                    client.onset(1)
                    assert not client.submit(
                        {"id": 1, "type": "partial", "text": command},
                        image,
                        description,
                    )
                    assert client.submit(
                        {"id": 1, "type": "final", "text": command}, image, description
                    )
                    try:
                        while (answer := client.poll()) is None:
                            await asyncio.sleep(0.01)
                        actual, latency = answer
                        row.update(
                            actual=actual,
                            latency_s=round(latency, 4),
                            correct=actual == expect,
                        )
                    except Exception as exc:  # noqa: BLE001 - retain every failed trial in the report
                        row.update(
                            actual=None,
                            correct=False,
                            error=f"{type(exc).__name__}: {str(exc)[:120]}",
                        )
                    print(
                        lang,
                        expect,
                        row["actual"],
                        row.get("latency_s"),
                        row.get("error", ""),
                        flush=True,
                    )
                    results.append(row)
                    (out / "results.json").write_text(
                        json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf8",
                    )
        finally:
            v.close()
    print("intent accuracy", sum(r["correct"] for r in results), len(results))


if __name__ == "__main__":
    name = sys.argv[1]
    if not name.isalnum():
        raise ValueError(name)
    target = ROOT / name
    target.mkdir(exist_ok=False)
    asyncio.run(check(target, PARAPHRASES if "--extra" in sys.argv else PROMPTS))
