"""Estimate the photographed arrangement for offline MuJoCo only.

Pixels are hand annotations of the two 640x480 images in the saved capture.
They cannot be reused after a change of view or rearrangement.
"""

import argparse
import json
from pathlib import Path

import numpy as np

VIEWS = [
    # Straight back edge, top faces of the two blocks, cable hole.
    (
        [[4, 100], [628, 108]],
        [[232, 315], [276, 321], [264, 358], [217, 352]],
        [[210, 247], [250, 252], [240, 283], [199, 278]],
        [182, 155],
    ),
    (
        [[121, 89], [496, -2]],
        [[428, 240], [489, 228], [526, 270], [458, 285]],
        [[313, 188], [371, 176], [394, 208], [334, 222]],
        [142, 141],
    ),
]
RIM = [[146, 225], [322, 230], [297, 479], [55, 469]]  # extrapolated rounded corners


def unit(v):
    return v / np.linalg.norm(v)


def fit(grid, annotations):
    edge, blue, yellow, hole = annotations
    regular = grid[:, 1] % 34 == 110 % 34
    xyz = grid[regular, 2:]
    rng = np.random.default_rng(8)
    keep = np.zeros(len(xyz), dtype=bool)
    for _ in range(450):
        p, b, r = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(b - p, r - p)
        if np.linalg.norm(n) < 1:
            continue
        trial = np.abs((xyz - p) @ unit(n)) < 4
        if trial.sum() > keep.sum():
            keep = trial
    if keep.sum() < 70:
        raise ValueError("No dominant desk plane")
    for _ in range(3):
        m = xyz[keep].mean(0)
        n = np.linalg.svd(xyz[keep] - m, full_matrices=False)[2][-1]
        if n[1] > 0:
            n = -n
        d = -m @ n
        err = xyz @ n + d
        keep = np.abs(err) < 4
    design = np.c_[grid[:, :2], np.ones(len(grid))]
    xy = grid[:, 2:4] / grid[:, 4, None]
    C = np.linalg.lstsq(design, xy, rcond=None)[0]

    def rays(uv, h):
        ray = np.c_[np.c_[uv, np.ones(len(uv))] @ C, np.ones(len(uv))]
        return ray * ((h - d) / (ray @ n))[:, None]

    forward = unit(np.cross(n, np.diff(rays(edge, 0), axis=0)[0]))
    basis = np.array([forward, np.cross(n, forward), n])

    def desk(uv, h):
        return rays(uv, h) @ basis.T + [0, 0, d]

    h = float(np.median(grid[~regular, 2:] @ n + d))
    faces = [desk(q, h) for q in (blue, yellow)]
    points = np.vstack([f.mean(0) for f in faces] + [desk([hole], 0)])
    sizes = np.linalg.norm(faces[0] - np.roll(faces[0], 1, axis=0), axis=1)
    return (
        {
            "height_mm": d,
            "tilt_deg": np.degrees(np.arcsin(-n[2])),
            "inliers": int(keep.sum()),
            "samples": len(xyz),
            "plane_rms_mm": np.sqrt(np.mean(err[keep] ** 2)),
            "top_mm": h,
            "blue_edge_mm": sizes.tolist(),
        },
        points,
        faces,
        desk,
    )


def heading(face):
    # Mean direction of the edges running away from the camera.
    x, y = (face[0] + face[1] - face[2] - face[3])[:2]
    return float(np.degrees(np.arctan2(y, x)))


def survey(capture, state):
    results = [
        fit(np.array(json.loads((capture / f"grid{i}.json").read_text())), a)
        for i, a in enumerate(VIEWS)
    ]
    left, right = results
    info, points, faces, desk = left
    tray = desk(RIM, 17)
    sizes = np.linalg.norm(tray - np.roll(tray, 1, axis=0), axis=1)
    mount = np.array([0, -290])
    relative = points[:2, :2] + mount
    wrist_origins = points[:, :2] - right[1][:, :2] + mount
    meta = json.loads(state.read_text())["after"]
    return {
        "kind": "simulation_only.photo_desk.v1",
        "capture": capture.name,
        "feedback_capture": state.parent.name,
        "assumptions": [
            "Robot forward perpendicular to rear desk edge",
            "Global camera optical center 290 mm right and 440 mm up",
            "40 mm cubes, 2 mm tray floor, 17 mm lip, 3 mm walls",
            "Yellow top shares blue height. Rigid attachments and loose cables not surveyed.",
        ],
        "camera_observations": [info, right[0]],
        "blue_xy_mm": relative[0].tolist(),
        "yellow_xy_mm": relative[1].tolist(),
        "block_yaw_deg": [heading(q) for q in faces],
        "tray_xy_mm": (tray.mean(0)[:2] + mount).tolist(),
        "tray_length_width_mm": [sizes[::2].mean(), sizes[1::2].mean()],
        "tray_yaw_deg": heading(tray),
        "desk_z_mm": 440 - info["height_mm"],
        "wrist_xy_spread_mm": np.ptp(wrist_origins, axis=0).tolist(),
        "wrist_estimated_mm": [
            *wrist_origins[:2].mean(0),
            right[0]["height_mm"] + 440 - info["height_mm"],
        ],
        "yaw_3deg_shift_mm": 2
        * np.sin(np.deg2rad(1.5))
        * np.linalg.norm(points[0, :2]),
        "observed_joints_deg": meta["joint_deg"],
        "observed_opening_mm": meta["gripper_mm"],
        "reported_flange_mm": meta["pose_mm_deg"][:3],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "state", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    scene = survey(args.capture, args.state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(scene, indent=2, allow_nan=False)
    args.output.write_text(output, encoding="utf8")
    print(output)
