"""Compare right-side fixed-camera offsets at identical recorded PiPER poses.

The camera stays level in X with the base, at z=0.50 m. Its aim and
field of view match dual_view's current default. Only rendering changes.
"""

import csv
import itertools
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

OUT = Path(os.environ.get("FLOWRUA_DUAL_DIR", ROOT.parent / "out" / "dual")) / "side_audit"
DISTANCES = (0.20, 0.30, 0.40)
DEFAULT = dual_view.MOUNTS["global"]


def hull(points):
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return points

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(ps):
        out = []
        for p in ps:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    return half(points)[:-1] + half(reversed(points))[:-1]


def silhouette(m, d, geom, cam, focal):
    """Projected red box silhouette, clipped by the image bounds."""
    corners = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[geom]
    world = corners @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
    local = (world - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
    if np.any(local[:, 2] >= -1e-6):
        return None
    uv = np.column_stack(
        (
            319.5 + focal * local[:, 0] / -local[:, 2],
            239.5 - focal * local[:, 1] / -local[:, 2],
        )
    )
    polygon = hull(uv)
    area = (
        abs(
            sum(
                a[0] * b[1] - b[0] * a[1]
                for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True)
            )
        )
        / 2
    )
    im = Image.new("1", (640, 480))
    ImageDraw.Draw(im).polygon(polygon, fill=1)
    return float(area), np.asarray(im, dtype=bool)


def scan(distance):
    eye = (0.0, -distance, 0.50)
    dual_view.MOUNTS["global"] = (eye, *DEFAULT[1:])
    rows, pictures = [], {}
    try:
        for key in ("01", "02", "03", "04", "05"):
            folder = Path(os.environ.get("FLOWRUA_RUNS_DIR", ROOT.parent / "out" / "live")) / key
            event = json.loads((folder / "events.json").read_text(encoding="utf8"))
            with np.load(folder / "trace.npz", allow_pickle=False) as z:
                trace = {k: z[k] for k in ("qpos", "qvel", "phase")}
            b = Bench(key, dual=True)
            m, d = b.model, b.data
            cam, red = m.camera("global").id, m.geom("red_geom").id
            fingers = np.flatnonzero(
                np.isin(m.geom_bodyid, [m.body(n).id for n in ("link7", "link8")])
            )
            pads = (
                {
                    c: [m.geom(f"{c}_{j}").id for j in range(3)]
                    for c in ("BLUE", "YELLOW", "GREEN")
                }
                if key != "05"
                else {
                    c: [m.geom(f"{c}_{j}").id for j in range(3)]
                    for c in ("BLUE", "YELLOW")
                }
                | {"GREEN": [m.geom("cap").id]}
            )
            table = m.geom("task_table").id
            focal = 480 / (2 * np.tan(np.deg2rad(m.cam_fovy[cam]) / 2))
            intr = Intrinsics(640, 480, focal, focal, 319.5, 239.5)
            renderer = mj.Renderer(m, height=480, width=640)
            try:
                for tick, phase in samples(trace, event):
                    d.qpos[:] = trace["qpos"][tick]
                    d.qvel[:] = trace["qvel"][tick]
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera="global")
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
                    is_geom = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
                    red_mask = is_geom & (seg[..., 0] == red)
                    frame = Frame(rgb, depth, 0.0, "sim-global", intr)
                    hits = red_targets(frame)
                    hit = hits[0] if hits else None
                    matched = hit is not None and bool(
                        red_mask[hit.pixel[1], hit.pixel[0]]
                    )
                    projection = silhouette(m, d, red, cam, focal)
                    if projection is None:
                        full_area, clipped_area, occluded = None, None, None
                    else:
                        full_area, projected = projection
                        clipped_area = int(projected.sum())
                        visible_inside = int((red_mask & projected).sum())
                        occluded = (
                            1 - visible_inside / clipped_area if clipped_area else None
                        )
                    row = {
                        "distance_m": distance,
                        "case": key,
                        "tick": tick,
                        "phase": phase,
                        "red_px": int(red_mask.sum()),
                        "matched": matched,
                        "false_top": hit is not None and not matched,
                        "red_projected_px": full_area,
                        "red_in_frame_px": clipped_area,
                        "red_occluded_fraction": occluded,
                        "finger_px": int(
                            (is_geom & np.isin(seg[..., 0], fingers)).sum()
                        ),
                        "table_px": int((is_geom & (seg[..., 0] == table)).sum()),
                    }
                    for color, geoms in pads.items():
                        row[color.lower() + "_px"] = int(
                            (is_geom & np.isin(seg[..., 0], geoms)).sum()
                        )
                    rows.append(row)
                    if (key, phase) in {
                        ("02", "interruption"),
                        ("03", "interruption"),
                        ("04", "new_plan"),
                    }:
                        pictures[key, phase] = Image.fromarray(rgb)
            finally:
                renderer.close()
            print(distance, key, len(rows), flush=True)
    finally:
        dual_view.MOUNTS["global"] = DEFAULT
    return rows, pictures


def summarize(rows):
    out = {
        "poses": len(rows),
        "matched": sum(r["matched"] for r in rows),
        "false_top": sum(r["false_top"] for r in rows),
    }
    for field in (
        "red_px",
        "finger_px",
        "table_px",
        "blue_px",
        "yellow_px",
        "green_px",
    ):
        values = [r[field] for r in rows]
        out[field] = {
            "visible_ge100": sum(v >= 100 for v in values),
            "median": float(np.median(values)),
        }
    occ = [
        r["red_occluded_fraction"]
        for r in rows
        if r["red_occluded_fraction"] is not None
    ]
    out["median_in_frame_red_occlusion"] = float(np.median(occ)) if occ else None
    return out


def montage(pictures):
    canvas = Image.new("RGB", (1296, 1132), "#102234")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("arial.ttf", 22)
    small = ImageFont.truetype("arial.ttf", 17)
    draw.text(
        (18, 8), "Right-side global camera: 20 / 30 / 40 cm", font=font, fill="white"
    )
    draw.text(
        (18, 37),
        "Same robot poses, eye at x=0, z=0.50 m. Aim and field of view fixed.",
        font=small,
        fill="#b8cddd",
    )
    for j, dist in enumerate(DISTANCES):
        x = 12 + j * 430
        draw.text(
            (x, 67), f"Right offset {dist * 100:.0f} cm", font=font, fill="#70e6d4"
        )
        for i, key in enumerate(
            (("02", "interruption"), ("03", "interruption"), ("04", "new_plan"))
        ):
            y = 98 + i * 335
            canvas.paste(pictures[dist][key].resize((416, 312)), (x, y))
            draw.text(
                (x + 3, y + 312), f"Case {key[0]} / {key[1]}", font=small, fill="white"
            )
    draw.text(
        (18, 1112),
        "Synthetic camera geometry and visibility. Verify the physical mount and RGB-D range on site.",
        font=small,
        fill="#b8cddd",
    )
    canvas.save(OUT / "comparison.jpg", quality=92)


def merge_wrist():
    """Combine existing matched-pose wrist observations without rendering."""
    with (OUT / "observations.csv").open(encoding="utf8") as f:
        side = list(csv.DictReader(f))
    old = Path(os.environ.get("FLOWRUA_DUAL_DIR", ROOT.parent / "out" / "dual")) / "perception" / "observations.csv"
    with old.open(encoding="utf8") as f:
        wrist = {
            (r["case"], r["tick"], r["phase"]): r["matched"] == "True"
            for r in csv.DictReader(f)
            if r["camera"] == "wrist" and r["hole_radius_px"] == "0"
        }
    paired, metrics = [], {}
    for distance in DISTANCES:
        batch = [r for r in side if float(r["distance_m"]) == distance]
        keys = {(r["case"], r["tick"], r["phase"]) for r in batch}
        if len(batch) != len(wrist) or keys != set(wrist):
            raise ValueError("Wrist and global poses do not match")
        counts = {
            "poses": len(batch),
            "global": 0,
            "wrist": 0,
            "joint": 0,
            "both": 0,
            "wrist_recovered": 0,
            "global_only": 0,
            "neither": 0,
        }
        misses = {}
        for r in batch:
            key = (r["case"], r["tick"], r["phase"])
            g, w = r["matched"] == "True", wrist[key]
            counts["global"] += g
            counts["wrist"] += w
            counts["joint"] += g or w
            counts["both"] += g and w
            counts["wrist_recovered"] += not g and w
            counts["global_only"] += g and not w
            counts["neither"] += not g and not w
            if not g:
                misses.setdefault(
                    r["phase"], {"global_misses": 0, "wrist_recovered": 0}
                )
                misses[r["phase"]]["global_misses"] += 1
                misses[r["phase"]]["wrist_recovered"] += w
            paired.append(
                {
                    "distance_m": distance,
                    "case": key[0],
                    "tick": key[1],
                    "phase": key[2],
                    "global": g,
                    "wrist": w,
                    "joint": g or w,
                    "wrist_recovered": not g and w,
                }
            )
        metrics[str(distance)] = {**counts, "global_misses_by_phase": misses}
    report = {
        "scope": "Either camera's top color candidate lands on red. "
        "Wrist observations are the original mount with no synthetic holes. "
        "Recovered means global missed and wrist matched.",
        "metrics": metrics,
    }
    (OUT / "dual_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    with (OUT / "paired_dual.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    print(json.dumps(report, indent=2))


def main():
    if DEFAULT != ((0.0, -0.30, 0.50), (0.364, -0.018, 0.125), (0, 0, 1), 53.0):
        raise ValueError(
            "Default global mount changed. Review camera pose before comparing."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pictures = [], {}
    for dist in DISTANCES:
        batch, pictures[dist] = scan(dist)
        rows.extend(batch)
    with (OUT / "observations.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "scope": "Synthetic RGB-D at identical recorded poses. Red match means the top color "
        "candidate pixel lies on the red geom. Occlusion estimates compare visible red "
        "pixels with the projected box silhouette within the image. Pad visibility "
        "counts segmented pixels, including when occupied or out of view.",
        "global_aim_m": DEFAULT[1],
        "vertical_fov_deg": DEFAULT[3],
        "wrist_mount_unchanged": dual_view.MOUNTS["wrist"],
        "metrics": {
            str(dist): summarize([r for r in rows if r["distance_m"] == dist])
            for dist in DISTANCES
        },
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    montage(pictures)
    print(json.dumps(report, indent=2))
    merge_wrist()


if __name__ == "__main__":
    if "--merge-only" in sys.argv:
        merge_wrist()
    else:
        main()
