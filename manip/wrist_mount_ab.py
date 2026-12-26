"""A/B wrist mount experiment on the same recorded poses. No hardware access.

Run with python wrist_mount_ab.py.
The mount positions, field of view and depth are synthetic.
"""

import csv
import json
import os
import sys
from pathlib import Path

import dual_view
import mujoco as mj
import numpy as np
from bench import Bench
from dual_perception import samples
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hardware"))
from rgbd_live import Frame, Intrinsics, red_targets

OUT = Path(os.environ.get("FLOWRUA_DUAL_DIR", ROOT.parent / "out" / "dual")) / "perception_alt"
ORIGINAL = dual_view.MOUNTS["wrist"]
ALTERNATIVE = ((-0.145, 0, -0.080), (0, 0, 0.141), (-1, 0, 0), 55.0)
LIMITS = (0.10, 0.15, 0.18, 0.20, 0.25)
EXAMPLES = {("01", "interruption"), ("03", "interruption"), ("04", "new_plan")}


def scan(mount, label):
    dual_view.MOUNTS["wrist"] = mount
    rows, pictures = [], {}
    try:
        for key in ("01", "02", "03", "04", "05"):
            path = Path(os.environ.get("FLOWRUA_RUNS_DIR", ROOT.parent / "out" / "live")) / key
            event = json.loads((path / "events.json").read_text(encoding="utf8"))
            with np.load(path / "trace.npz", allow_pickle=False) as z:
                trace = {k: z[k] for k in ("qpos", "qvel", "phase")}
            b = Bench(key, dual=True)
            m, d = b.model, b.data
            cam, red = m.camera("wrist").id, m.geom("red_geom").id
            finger_bodies = [m.body(n).id for n in ("link7", "link8")]
            finger_geoms = np.flatnonzero(np.isin(m.geom_bodyid, finger_bodies))
            f = 480 / (2 * np.tan(np.deg2rad(m.cam_fovy[cam]) / 2))
            intr = Intrinsics(640, 480, f, f, 319.5, 239.5)
            renderer = mj.Renderer(m, height=480, width=640)
            try:
                for tick, phase in samples(trace, event):
                    d.qpos[:] = trace["qpos"][tick]
                    d.qvel[:] = trace["qvel"][tick]
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera="wrist")
                    rgb = renderer.render().copy()
                    renderer.enable_depth_rendering()
                    try:
                        depth = renderer.render().copy()
                    finally:
                        renderer.disable_depth_rendering()
                    depth[(depth > 3) | ~np.isfinite(depth)] = 0
                    renderer.enable_segmentation_rendering()
                    try:
                        seg = renderer.render().copy()
                    finally:
                        renderer.disable_segmentation_rendering()
                    geom_mask = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
                    red_mask = geom_mask & (seg[..., 0] == red)
                    finger_mask = geom_mask & np.isin(seg[..., 0], finger_geoms)
                    frame = Frame(rgb, depth, 0.0, "sim-wrist", intr)
                    hits = red_targets(frame)
                    hit = hits[0] if hits else None
                    matched = hit is not None and bool(
                        red_mask[hit.pixel[1], hit.pixel[0]]
                    )
                    zval = float(depth[hit.pixel[1], hit.pixel[0]]) if matched else None
                    rows.append(
                        {
                            "mount": label,
                            "case": key,
                            "tick": tick,
                            "phase": phase,
                            "red_pixels": int(red_mask.sum()),
                            "finger_pixels": int(finger_mask.sum()),
                            "matched": matched,
                            "false_top": hit is not None and not matched,
                            "depth_m": zval,
                        }
                    )
                    if (key, phase) in EXAMPLES:
                        pictures[key, phase] = Image.fromarray(rgb)
            finally:
                renderer.close()
            print(label, key, len(rows), flush=True)
    finally:
        dual_view.MOUNTS["wrist"] = ORIGINAL
    return rows, pictures


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def montage(pics):
    canvas = Image.new("RGB", (1320, 1120), "#102234")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 12), "Wrist camera mount comparison", font=font(29), fill="#ffffff")
    draw.text(
        (24, 50),
        "Simulated mounts in link6 coordinates (m). Both aim at (0, 0, 0.141).",
        font=font(19),
        fill="#b8cddd",
    )
    for j, (label, mount) in enumerate(
        (("Original", ORIGINAL), ("Set back", ALTERNATIVE))
    ):
        x = 20 + j * 650
        draw.text((x, 86), f"{label}  eye {mount[0]}", font=font(22), fill="#70e6d4")
    for i, key in enumerate(sorted(EXAMPLES)):
        y = 122 + i * 322
        for j, label in enumerate(("original", "alternative")):
            im = pics[label][key].resize((416, 312))
            x = 20 + j * 650
            canvas.paste(im, (x, y))
            draw.text((x + 425, y + 12), f"Case {key[0]}", font=font(18), fill="white")
            draw.text(
                (x + 425, y + 40),
                key[1].replace("_", " "),
                font=font(17),
                fill="#b8cddd",
            )
    draw.text(
        (24, 1090),
        "Synthetic RGB-D, not a measured D435 range or calibration.",
        font=font(17),
        fill="#b8cddd",
    )
    canvas.save(OUT / "comparison.jpg", quality=92)


def summarize(rows):
    return {
        "poses": len(rows),
        "matched": sum(r["matched"] for r in rows),
        "false_top": sum(r["false_top"] for r in rows),
        "red_visible_ge100px": sum(r["red_pixels"] >= 100 for r in rows),
        "finger_visible_ge100px": sum(r["finger_pixels"] >= 100 for r in rows),
        "median_finger_pixels": float(np.median([r["finger_pixels"] for r in rows])),
        "retained_by_optical_near_limit_m": {
            str(z): sum(r["depth_m"] is not None and r["depth_m"] >= z for r in rows)
            for z in LIMITS
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, pics = [], {}
    for label, mount in (("original", ORIGINAL), ("alternative", ALTERNATIVE)):
        rows, pictures = scan(mount, label)
        all_rows.extend(rows)
        pics[label] = pictures
    with (OUT / "observations.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    report = {
        "scope": "Synthetic wrist mounts at the same recorded poses. Optical near limits "
        "filter original matched candidate depth; no sensor noise or physical camera calibration. "
        "Finger visibility counts pixels of link7/link8 geometry, not grasp quality.",
        "mounts": {"original": ORIGINAL, "alternative": ALTERNATIVE},
        "metrics": {
            label: summarize([r for r in all_rows if r["mount"] == label])
            for label in ("original", "alternative")
        },
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    montage(pics)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
