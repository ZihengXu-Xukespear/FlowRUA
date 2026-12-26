"""Offline fixed-camera calibration. No hardware or network access.

Collect corresponding points in the RealSense optical frame and PiPER base
frame in meters. Use Frame.point(u, v) for camera_xyz, and measure the same
physical feature in the robot base frame for base_xyz. Collect at least six
distributed fitting points and three separately measured validation points.
Use the same camera mount, serial number and base origin during deployment.

    python extrinsics.py --template
    python extrinsics.py points.json calibration.json

The output maps homogeneous column vectors from camera to base:
    p_base = T_base_from_camera[:3, :3] @ p_camera + T_base_from_camera[:3, 3]
Output files must not already exist. Failed calibrations produce no output.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

MIN_FIT = 6
MIN_CHECK = 3
RMS_LIMIT_M = 0.010
MAX_LIMIT_M = 0.020
MIN_SEPARATION_M = 0.015


def template():
    """Return an intentionally incomplete template that cannot be calibrated."""

    def blank():
        return {"camera_xyz": [None] * 3, "base_xyz": [None] * 3}

    return {
        "serial": None,
        "units": "m",
        "camera_frame": "realsense_optical",
        "base_frame": "piper_base",
        "mount": "fixed_eye_to_hand",
        "fit": [blank() for _ in range(MIN_FIT)],
        "check": [blank() for _ in range(MIN_CHECK)],
    }


def points(rows, minimum, label, target_field="base_xyz"):
    if not isinstance(rows, list) or len(rows) < minimum:
        raise ValueError(f"{label}: at least {minimum} paired points required")
    camera, base = [], []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: each point must be an object")  # noqa: TRY004 - malformed JSON input
        for field, output in (("camera_xyz", camera), (target_field, base)):
            xyz = row.get(field)
            if (
                not isinstance(xyz, list)
                or len(xyz) != 3
                or any(type(v) not in (int, float) for v in xyz)
            ):
                raise ValueError(
                    f"{label}: {field} must contain three numbers in meters"
                )
            output.append(xyz)
    camera, base = np.asarray(camera, dtype=float), np.asarray(base, dtype=float)
    if not np.isfinite(camera).all() or not np.isfinite(base).all():
        raise ValueError(f"{label}: coordinates must be finite")
    if np.any(camera[:, 2] < 0.05) or np.any(camera[:, 2] > 10):
        raise ValueError(f"{label}: camera depth outside 0.05–10 m; check units")
    if np.any(np.linalg.norm(base, axis=1) > 3):
        raise ValueError(f"{label}: base coordinates exceed 3 m; check units")
    return camera, base


def check_geometry(xyz, label):
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    pair_distances = distances[np.triu_indices(len(xyz), 1)]
    if np.min(pair_distances) < MIN_SEPARATION_M:
        raise ValueError(
            f"{label}: points must be separated by at least {MIN_SEPARATION_M} m"
        )
    if np.max(pair_distances) < 0.05:
        raise ValueError(f"{label}: point spread must span at least 0.05 m")
    singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    # Planar points are sufficient for rigid registration, collinear points
    # are not. The ratio rejects near-collinearity at any scale.
    if singular[1] < 0.01 or singular[1] / singular[0] < 0.12:
        raise ValueError(f"{label}: points are collinear or too nearly collinear")


def residuals(camera, base, rotation, translation):
    return np.linalg.norm(camera @ rotation.T + translation - base, axis=1)


def metrics(errors):
    return {
        "rms_m": float(np.sqrt(np.mean(errors**2))),
        "max_m": float(errors.max()),
        "per_point_m": errors.tolist(),
    }


def calibrate(data, *, wrist=False):
    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object")  # noqa: TRY004 - malformed JSON input
    frames = (
        (("flange_frame", "piper_flange"), ("mount", "wrist_eye_in_hand"))
        if wrist
        else (("base_frame", "piper_base"), ("mount", "fixed_eye_to_hand"))
    )
    for field, expected in (
        ("units", "m"),
        ("camera_frame", "realsense_optical"),
        *frames,
    ):
        if data.get(field) != expected:
            raise ValueError(f"{field} must be {expected!r}")
    serial = data.get("serial")
    if (
        not isinstance(serial, str)
        or not serial.isalnum()
        or not 4 <= len(serial) <= 32
    ):
        raise ValueError("A RealSense serial number is required")
    target_field = "flange_xyz" if wrist else "base_xyz"
    fc, fb = points(data.get("fit"), MIN_FIT, "fit", target_field)
    cc, cb = points(data.get("check"), MIN_CHECK, "check", target_field)
    for xyz, label in (
        (fc, "fit camera"),
        (fb, "fit base"),
        (cc, "check camera"),
        (cb, "check base"),
    ):
        check_geometry(xyz, label)
    for a, b, label in ((fc, cc, "camera"), (fb, cb, "base")):
        if np.any(np.linalg.norm(a[:, None] - b[None, :], axis=2) < MIN_SEPARATION_M):
            raise ValueError(
                f"Independent check points overlap fit points in {label} frame"
            )
    # A rigid transform preserves pairwise distances. Reject gross unit
    # errors and mismatched pairs before fitting.
    all_c, all_b = np.vstack((fc, cc)), np.vstack((fb, cb))
    dc = np.linalg.norm(all_c[:, None] - all_c[None, :], axis=2)
    db = np.linalg.norm(all_b[:, None] - all_b[None, :], axis=2)
    if np.any(np.abs(dc - db) > np.maximum(0.020, 0.10 * dc)):
        raise ValueError(
            "Pair distances disagree; check units, point pairing and frame origins"
        )
    c0, b0 = fc.mean(axis=0), fb.mean(axis=0)
    u, _, vt = np.linalg.svd((fc - c0).T @ (fb - b0))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = b0 - rotation @ c0
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8):
        raise ValueError("Invalid rigid rotation")
    fit_errors = residuals(fc, fb, rotation, translation)
    check_errors = residuals(cc, cb, rotation, translation)
    fit_stats, check_stats = metrics(fit_errors), metrics(check_errors)
    for label, stats in (("fit", fit_stats), ("check", check_stats)):
        if stats["rms_m"] > RMS_LIMIT_M or stats["max_m"] > MAX_LIMIT_M:
            raise ValueError(
                f"{label} residuals exceed limits: RMS {stats['rms_m']:.4f} m, "
                f"max {stats['max_m']:.4f} m"
            )
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    result = {
        "schema": "piper.wrist_camera_extrinsics.v1"
        if wrist
        else "piper.fixed_camera_extrinsics.v1",
        "serial": serial,
        "units": "m",
        "camera_frame": "realsense_optical",
        "mount": "wrist_eye_in_hand" if wrist else "fixed_eye_to_hand",
        "fit": fit_stats,
        "check": check_stats,
        "limits_m": {"rms": RMS_LIMIT_M, "max": MAX_LIMIT_M},
    }
    result["flange_frame" if wrist else "base_frame"] = (
        "piper_flange" if wrist else "piper_base"
    )
    result["T_flange_from_camera" if wrist else "T_base_from_camera"] = (
        transform.tolist()
    )
    return result


def write_calibration(source, destination, *, wrist=False):
    raw = Path(source).read_bytes()
    result = calibrate(json.loads(raw), wrist=wrist)
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    result["created_utc"] = datetime.now(UTC).isoformat()
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    # Exclusive creation protects an existing calibration from accidental overwrite.
    with Path(destination).open("x", encoding="utf-8") as out:
        out.write(content)
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument(
        "--template", action="store_true", help="Print an empty input template"
    )
    args = parser.parse_args()
    if args.template:
        if args.source or args.destination:
            parser.error("--template cannot be combined with file arguments")
        print(json.dumps(template(), indent=2))
        return
    if not args.source or not args.destination:
        parser.error("source and destination are required")
    try:
        result = write_calibration(args.source, args.destination)
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Calibration failed: {exc}\n")
    print(
        f"Saved {args.destination}; check RMS {result['check']['rms_m']:.4f} m, "
        f"max {result['check']['max_m']:.4f} m"
    )


if __name__ == "__main__":
    main()
