"""Offline evaluation of RGB-D red-block candidates at recorded PiPER poses.

Runs only in MuJoCo. Uses the physical red geom's segmentation as ground truth.
Distances to the block center include the visible-surface offset. Depth holes
are synthetic disks at the optical center and do not model D435 noise.
"""

import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from bench import Bench
from dual_view import DualView

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hardware"))
from rgbd_live import red_targets

OUT = Path(os.environ.get("FLOWRUA_DUAL_DIR", ROOT.parent / "out" / "dual")) / "perception"
RADII = (0, 4, 12, 24, 48)


def samples(trace, event):
    """Include each first occurrence of a phase, plus mid-phase and the cut."""
    phases = trace["phase"]
    picked = {(0, "idle")}
    for phase in dict.fromkeys(phases.tolist()):
        indices = np.flatnonzero(phases == phase)
        if phase == "done":
            picked.add((int(indices[-1]), "done"))
            continue
        # Separate occurrences of a phase during a multi-stage task.
        for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            picked.add((int(part[0] + (part[-1] - part[0]) // 2), str(phase)))
    cut = int(event["interrupt"])
    picked.add((cut, "interruption"))
    turn = int(event["turns"][1]["received"])
    picked.add((turn, "new_plan"))
    return sorted(picked)


def measure(frame, seg, geom, center, cam_pos, cam_rot):
    mask = (seg[..., 0] == geom) & (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
    pixels = int(mask.sum())
    hits = red_targets(frame)
    best = hits[0] if hits else None
    matched = False
    error = None
    if best is not None:
        x, y = best.pixel
        matched = bool(mask[y, x])
        if matched:
            # RealSense optical axes are +x right, +y down, +z forward.
            world = cam_pos + cam_rot @ (best.xyz * np.array([1.0, -1.0, -1.0]))
            error = float(np.linalg.norm(world - center) * 1000)
    return {
        "visible_px": pixels,
        "eligible": pixels >= 100,
        "candidates": len(hits),
        "matched": matched,
        "false_top": best is not None and not matched,
        "center_error_mm": error,
        "pixel_x": best.pixel[0] if best else None,
        "pixel_y": best.pixel[1] if best else None,
    }


def evaluate(key):
    path = Path(os.environ.get("FLOWRUA_RUNS_DIR", ROOT.parent / "out" / "live")) / key
    event = json.loads((path / "events.json").read_text(encoding="utf8"))
    with np.load(path / "trace.npz", allow_pickle=False) as archive:
        trace = {k: archive[k] for k in ("qpos", "qvel", "phase")}
    b = Bench(key, dual=True)
    m, d = b.model, b.data
    view = DualView(m)
    renderer = None
    try:
        renderer = mj.Renderer(m, height=480, width=640)
        renderer.enable_segmentation_rendering()
        geom = m.geom("red_geom").id
        cid = {name: m.camera(name).id for name in ("global", "wrist")}
        result = []
        for tick, phase in samples(trace, event):
            d.qpos[:] = trace["qpos"][tick]
            d.qvel[:] = trace["qvel"][tick]
            mj.mj_forward(m, d)
            pair = view.capture(d)
            center = b.xyz()
            for name, frame in (
                ("global", pair.global_frame),
                ("wrist", pair.wrist_frame),
            ):
                renderer.update_scene(d, camera=name)
                seg = renderer.render().copy()
                pos = d.cam_xpos[cid[name]].copy()
                rot = d.cam_xmat[cid[name]].reshape(3, 3).copy()
                for radius in (0,) if name == "global" else RADII:
                    if radius:
                        depth = frame.depth_m.copy()
                        y, x = np.ogrid[: depth.shape[0], : depth.shape[1]]
                        depth[
                            (x - frame.intrinsics.ppx) ** 2
                            + (y - frame.intrinsics.ppy) ** 2
                            <= radius**2
                        ] = 0
                        current = replace(frame, depth_m=depth)
                    else:
                        current = frame
                    result.append(
                        {
                            "case": key,
                            "tick": tick,
                            "phase": phase,
                            "camera": name,
                            "hole_radius_px": radius,
                            **measure(current, seg, geom, center, pos, rot),
                        }
                    )
        return result
    finally:
        if renderer is not None:
            renderer.close()
        view.close()


def summary(rows):
    eligible = [r for r in rows if r["eligible"]]
    errors = [r["center_error_mm"] for r in rows if r["center_error_mm"] is not None]
    return {
        "samples": len(rows),
        "visible_ge100px": len(eligible),
        "matched": sum(r["matched"] for r in rows),
        "false_top": sum(r["false_top"] for r in rows),
        "eligible_misses": sum(not r["matched"] for r in eligible),
        "median_center_error_mm": float(np.median(errors)) if errors else None,
    }


def near_limits():
    """Ray-cast existing top-candidate pixels against the oriented red box.

    This needs kinematic forward evaluation only. Counts describe the original
    candidates retained by a depth cutoff, without rerunning color detection.
    """
    with (OUT / "observations.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    selected = [
        r
        for r in records
        if r["camera"] == "wrist"
        and r["hole_radius_px"] == "0"
        and r["matched"] == "True"
    ]
    depths = []
    for key in ("01", "02", "03", "04", "05"):
        b = Bench(key, dual=True)
        m, d = b.model, b.data
        gid, cid = m.geom("red_geom").id, m.camera("wrist").id
        f = 480 / (2 * np.tan(np.deg2rad(m.cam_fovy[cid]) / 2))
        with np.load(Path(os.environ.get("FLOWRUA_RUNS_DIR", ROOT.parent / "out" / "live")) / key / "trace.npz", allow_pickle=False) as trace:
            qpos = trace["qpos"]
        for row in selected:
            if row["case"] != key:
                continue
            tick = int(row["tick"])
            d.qpos[:] = qpos[tick]
            mj.mj_forward(m, d)
            u, v = int(row["pixel_x"]), int(row["pixel_y"])
            ray = d.cam_xmat[cid].reshape(3, 3) @ np.array(
                [(u - 319.5) / f, -(v - 239.5) / f, -1.0]
            )
            rot = d.geom_xmat[gid].reshape(3, 3)
            origin = rot.T @ (d.cam_xpos[cid] - d.geom_xpos[gid])
            direction = rot.T @ ray
            half = m.geom_size[gid]
            lo, hi = 0.0, float("inf")
            for o, dr, h in zip(origin, direction, half, strict=True):
                if abs(dr) < 1e-12:
                    if abs(o) > h:
                        hi = -1
                        break
                else:
                    a, c = sorted(((-h - o) / dr, (h - o) / dr))
                    lo, hi = max(lo, a), min(hi, c)
            if hi < lo or not np.isfinite(lo) or lo <= 0:
                raise ValueError(f"Candidate ray misses red box: {key} {tick}")
            depths.append(
                {
                    "case": key,
                    "tick": tick,
                    "phase": row["phase"],
                    "optical_depth_m": float(lo),
                }
            )
    limits = (0.10, 0.15, 0.18, 0.20, 0.25)
    report = {
        "scope": "Analytic ray-box intersection at previously matched wrist pixels. "
        "Counts apply an optical-depth cutoff to existing candidates without rerunning detection. "
        "Real sensor minimum range and depth holes may differ.",
        "matched_candidates": len(depths),
        "retained": {
            str(z): sum(r["optical_depth_m"] >= z for r in depths) for z in limits
        },
        "depth_quantiles_m": np.quantile(
            [r["optical_depth_m"] for r in depths], [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
    }
    (OUT / "near_limits.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    with (OUT / "wrist_depths.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(depths[0]))
        writer.writeheader()
        writer.writerows(depths)
    print(json.dumps(report, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ("01", "02", "03", "04", "05"):
        rows.extend(evaluate(key))
        print(key, len(rows), "camera-condition observations", flush=True)
    with (OUT / "observations.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_camera = {}
    for name, radius in [("global", 0), *(("wrist", r) for r in RADII)]:
        subset = [
            r for r in rows if r["camera"] == name and r["hole_radius_px"] == radius
        ]
        by_camera[f"{name}_hole_{radius}"] = summary(subset)
    global_rows = {
        (r["case"], r["tick"], r["phase"]): r for r in rows if r["camera"] == "global"
    }
    wrist_rows = [
        r for r in rows if r["camera"] == "wrist" and r["hole_radius_px"] == 0
    ]
    complement = {"wrist_only": 0, "global_only": 0, "both": 0, "neither": 0}
    for w in wrist_rows:
        g = global_rows[w["case"], w["tick"], w["phase"]]
        key = (
            "both"
            if g["matched"] and w["matched"]
            else "global_only"
            if g["matched"]
            else "wrist_only"
            if w["matched"]
            else "neither"
        )
        complement[key] += 1
    report = {
        "scope": "Recorded poses; synthetic RGB-D and perfect segmentation ground truth. "
        "Top red-color candidate must land on the red geom. Center error includes surface offset. "
        "Depth holes are synthetic center disks, not a physical sensor model.",
        "metrics": by_camera,
        "paired_complement": complement,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if "--near-only" not in sys.argv:
        main()
    near_limits()
