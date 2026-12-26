"""Contact-only PiPER desk trials. No physical action interface or export."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from desk_replay import orientation, prepare, scene_model
from ik import solve


def fk_errors(scene):
    rows = []
    for use_sdk in (False, True):
        m = scene_model(scene, sdk_geometry=use_sdk)
        d = mj.MjData(m)
        for name, angles, measured in [
            ("zero", [0] * 6, [56.127, 0, 213.266]),
            ("captured", scene["observed_joints_deg"], scene["reported_flange_mm"]),
        ]:
            d.qpos[:6] = np.deg2rad(angles)
            mj.mj_forward(m, d)
            actual = d.body("link6").xpos * 1000
            rows.append(
                {
                    "model": "sdk_geometry" if use_sdk else "original_xml",
                    "pose": name,
                    "flange_mm": actual.round(3).tolist(),
                    "error_mm": round(float(np.linalg.norm(actual - measured)), 3),
                }
            )
    return rows


def trial(
    scene, yaw_error=0, table_error=0, callback=None, *, color="blue", debug=False
):
    b = prepare(scene, yaw_error, table_error)
    m, d = b.model, b.data
    if color not in ("blue", "yellow"):
        raise ValueError("Unknown target")
    item, obstacle = ("red", "white") if color == "blue" else ("white", "red")
    initial = b.xyz(item)
    other = b.xyz(obstacle)
    # The simulation controller always assumes the nominal scene, even on
    # shifted trials. Never use simulator ground truth for re-centering.
    xy = np.array(scene[color + "_xy_mm"]) / 1000
    z = (scene["desk_z_mm"] + 22) / 1000
    yaw = scene["block_yaw_deg"][int(color == "yellow")]
    seed = np.array([-0.6, 1.6, -1.35, 0, 1, 0])
    contacts = set()
    tick = 0
    stable = 0
    peak = 0.0
    metrics = {}
    reason = "no_stable_lift"
    other_drift = 0.0
    max_tracking_mm = 0.0
    robot = {m.body(f"link{i}").id for i in range(1, 9)}
    target = b.oid[item]
    fingers = set(b.fingers)

    def names(contact):
        return "/".join(
            m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in contact.geom
        )

    extra = 12 if color == "yellow" else 0
    for phase, h, tilt, jaw, minimum in [
        ("approach", 0.076, 7 + extra, 0.035, 1.8),
        ("align", 0.046, extra, 0.035, 0.65),
        ("descend", 0.003, extra, 0.035, 0.7),
        ("close", 0.003, extra, 0, 0.82),
        ("lift", 0.068, extra, 0, 1.1),
        ("hold", 0.068, extra, 0, 0.65),
    ]:
        goal = np.r_[xy, z + h]
        q, residual = solve(m, b.scratch, b.tcp, seed, goal, orientation(tilt, yaw))
        if residual > 0.0005:
            reason = "ik_" + phase
            break
        seed = q
        start = d.ctrl.copy()
        seconds = max(minimum, 1.875 * max(abs(q - start[:6])) / 1.42)
        steps = math.ceil(seconds / 0.02)
        for k in range(steps + 16):
            u = min(1, (k + 1) / steps)
            blend = u**3 * (10 - 15 * u + 6 * u * u)
            ref = start[:6] + (q - start[:6]) * blend
            for _ in range(20):
                d.ctrl[:6] = ref
                d.ctrl[6] += np.clip(jaw - d.ctrl[6], -0.00005, 0.00005)
                mj.mj_step(m, d)
                for c in d.contact:
                    a, other_body = map(int, m.geom_bodyid[c.geom])
                    if a not in robot and other_body not in robot:
                        continue
                    if (a == target and other_body in fingers) or (
                        other_body == target and a in fingers
                    ):
                        continue
                    if c.dist < 0:
                        contacts.add(phase + ":" + names(c))
            mj.mj_forward(m, d)
            b.contacts()
            if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
                raise RuntimeError("invalid simulation")
            lift = float(b.xyz(item)[2] - initial[2]) * 1000
            peak = max(peak, lift)
            forces = b.forces[item]
            other_drift = max(
                other_drift, float(np.linalg.norm(b.xyz(obstacle) - other)) * 1000
            )
            tick += 1
            ok = min(forces) > 0.01 and lift >= 50 and not b.support[item]
            stable = stable + 1 if ok and phase == "hold" else 0
            metrics = {
                "phase": phase,
                "elapsed_s": round(tick * 0.02, 2),
                "lift_mm": round(lift, 2),
                "width_mm": round(float(d.qpos[6] - d.qpos[7]) * 1000, 2),
                "finger_n": forces.round(3).tolist(),
                "supported": bool(b.support[item]),
            }
            if callback and (tick % 2 == 0 or tick == 1):
                callback(b, metrics)
        tracking = 1000 * float(np.linalg.norm(b.tip() - goal))
        max_tracking_mm = max(max_tracking_mm, tracking)
        if debug:
            print(metrics, "end error", round(tracking, 2), "other contacts", contacts)
        if contacts:
            reason = "unintended_contact"
            break
        if phase == "close" and min(forces) <= 0.01:
            reason = "missing_two_finger_contact"
            break
        if phase == "hold" and stable >= 15 and other_drift < 2:
            reason = "stable"
    return {
        "target": color,
        "yaw_error_deg": yaw_error,
        "desk_height_error_mm": table_error,
        "success": reason == "stable",
        "reason": reason,
        "final": metrics,
        "peak_lift_mm": round(peak, 2),
        "stable_s": round(stable * 0.02, 2),
        "other_contacts": sorted(contacts),
        "other_block_displacement_mm": round(other_drift, 2),
        "max_phase_end_error_mm": round(max_tracking_mm, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    scene = json.loads(args.file.read_text())
    fk = fk_errors(scene)
    print("Observed flange position residuals", fk, flush=True)
    tests = [(0, 0)]
    if args.sweep:
        tests += [(k, 0) for k in (-5, -3, -2, -1, 1, 2, 3, 5)] + [
            (0, k) for k in (-10, -5, 5, 10)
        ]
    results = []
    for dx, dy in tests:
        result = trial(scene, dx, dy, debug=not args.sweep)
        print(dx, dy, result, flush=True)
        results.append(result)
    if args.sweep:
        args.file.with_name("trials.json").write_text(
            json.dumps(
                {"offline_only": True, "flange_checks": fk, "trials": results},
                indent=2,
                allow_nan=False,
            )
        )
