"""Render recorded physical state without modifying or advancing the control run."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from bench import HERE, Bench
from view import View


def render(k, proof=False):
    out = Path(os.environ.get("FLOWRUA_RUNS_DIR", HERE.parent / "out" / "live")) / k
    e = json.loads((out / "events.json").read_text())
    assert e.get("done")
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    q = np.load(out / "trace.npz")["qpos"]
    b = Bench(k)
    wide = View(b.model, 1120, 700)
    close = View(b.model, 416, 286, True)
    close.cam.azimuth = 188
    close.cam.elevation = -23
    close.cam.distance = 0.32
    prev = None
    t = time.monotonic()
    indices = []
    states = range(0, len(q), 2)
    if proof:
        states = [
            e["interrupt"],
            next(z[0] for z in e["history"] if z[1] == "transfer") + 16,
            next(z[0] for z in e["history"] if z[1] == "release") + 18,
            len(q) - 1,
        ]
        sheet = Image.new("RGB", (1200, 4 * 390))
    for r, i in enumerate(states):
        if proof or prev is None or np.max(abs(q[i] - prev)) > 0.00014:
            b.data.qpos[:] = q[i]
            mj.mj_forward(b.model, b.data)
            main = wide.frame(b.data)
            detail = close.frame(b.data)
            if proof:
                sheet.paste(main.resize((624, 390)), (0, r * 390))
                sheet.paste(detail.resize((566, 389)), (632, r * 390))
            else:
                img = Image.new("RGB", (1536, 700))
                img.paste(main, (0, 0))
                img.paste(detail, (1120, 0))
                img.save(cache / f"{i}.jpg", quality=96, subsampling=0)
                frame = i
            prev = q[i].copy()
        if not proof:
            indices.append(frame)
    wide.close()
    close.close()
    if proof:
        sheet.save(out / "proof.jpg", quality=91)
    else:
        (cache / "map.json").write_text(
            json.dumps(
                {
                    "indices": indices,
                    "source": hashlib.sha256(
                        (out / "trace.npz").read_bytes()
                    ).hexdigest(),
                }
            )
        )
    print(
        k,
        "rendered",
        len(set(indices)),
        "/",
        len(indices),
        round(time.monotonic() - t, 2),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k.isdigit():
            render(k, "--proof" in sys.argv)
