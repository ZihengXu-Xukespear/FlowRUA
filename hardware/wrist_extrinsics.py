"""Offline wrist calibration and time-aligned camera pose composition.

No hardware, network or robot control is accessed. All translations and point
coordinates use meters. T_A_from_B maps column vectors from B into A.
"""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
from extrinsics import MAX_LIMIT_M, MIN_CHECK, MIN_FIT, RMS_LIMIT_M, write_calibration

MAX_FRAME_AGE_S = 0.25
MAX_POSE_GAP_S = 0.10


def calibration_template():
    def blank():
        return {"camera_xyz": [None] * 3, "flange_xyz": [None] * 3}

    return {
        "serial": None,
        "units": "m",
        "camera_frame": "realsense_optical",
        "flange_frame": "piper_flange",
        "mount": "wrist_eye_in_hand",
        "fit": [blank() for _ in range(MIN_FIT)],
        "check": [blank() for _ in range(MIN_CHECK)],
    }


def composition_template():
    return {
        "now_s": None,
        "clock": None,
        "pose_verification": None,
        "camera": {
            "serial": None,
            "camera_frame": "realsense_optical",
            "clock": None,
            "timestamp_s": None,
        },
        "poses": [
            {
                "units": "m",
                "parent_frame": "piper_base",
                "child_frame": "piper_flange",
                "clock": None,
                "timestamp_s": None,
                "T_base_from_flange": None,
            }
            for _ in range(2)
        ],
    }


def number(value, label):
    if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return float(value)


def clock_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", value):
        raise ValueError("A shared clock identifier is required")
    return value


def rigid_transform(value, label, max_translation=3.0):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{label} must contain numbers")
        transform = raw.astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must be a 4x4 matrix") from exc
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{label} must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)
        or np.linalg.norm(transform[:3, 3]) > max_translation
    ):
        raise ValueError(f"{label} must be a proper rigid transform in meters")
    return transform


def rotation_to_quaternion(r):
    """Convert a proper rotation to a normalized wxyz quaternion."""
    trace = np.trace(r)
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [
            s / 4,
            (r[2, 1] - r[1, 2]) / s,
            (r[0, 2] - r[2, 0]) / s,
            (r[1, 0] - r[0, 1]) / s,
        ]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = np.zeros(4)
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1] = s / 4
        q[j + 1] = (r[j, i] + r[i, j]) / s
        q[k + 1] = (r[k, i] + r[i, k]) / s
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def quaternion_to_rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def interpolate(a, b, fraction):
    qa, qb = rotation_to_quaternion(a[:3, :3]), rotation_to_quaternion(b[:3, :3])
    dot = float(qa @ qb)
    if dot < 0:
        qb, dot = -qb, -dot
    dot = np.clip(dot, -1, 1)
    if dot > 0.9995:
        q = qa + fraction * (qb - qa)
    else:
        theta = np.arccos(dot)
        q = (
            np.sin((1 - fraction) * theta) * qa + np.sin(fraction * theta) * qb
        ) / np.sin(theta)
    out = np.eye(4)
    out[:3, :3] = quaternion_to_rotation(q)
    out[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
    return out


def validate_calibration(calibration):
    if not isinstance(calibration, dict):
        raise ValueError("Wrist calibration must be an object")  # noqa: TRY004 - invalid JSON
    for field, expected in (
        ("schema", "piper.wrist_camera_extrinsics.v1"),
        ("units", "m"),
        ("camera_frame", "realsense_optical"),
        ("flange_frame", "piper_flange"),
        ("mount", "wrist_eye_in_hand"),
    ):
        if calibration.get(field) != expected:
            raise ValueError(f"Calibration {field} must be {expected!r}")
    serial = calibration.get("serial")
    if (
        not isinstance(serial, str)
        or not serial.isalnum()
        or not 4 <= len(serial) <= 32
    ):
        raise ValueError("Invalid calibration serial")
    if not re.fullmatch(r"[0-9a-f]{64}", str(calibration.get("source_sha256", ""))):
        raise ValueError("Calibration lacks source provenance")
    for label, minimum in (("fit", MIN_FIT), ("check", MIN_CHECK)):
        stats = calibration.get(label)
        if not isinstance(stats, dict):
            raise ValueError(f"Missing {label} residual statistics")  # noqa: TRY004 - invalid JSON
        errors = np.asarray(stats.get("per_point_m"), dtype=float)
        if (
            errors.ndim != 1
            or len(errors) < minimum
            or not np.isfinite(errors).all()
            or np.any(errors < 0)
        ):
            raise ValueError(f"Invalid {label} residuals")
        rms = float(np.sqrt(np.mean(errors**2)))
        maximum = float(errors.max())
        if (
            not np.isclose(number(stats.get("rms_m"), label), rms, atol=1e-8, rtol=0)
            or not np.isclose(
                number(stats.get("max_m"), label), maximum, atol=1e-8, rtol=0
            )
            or rms > RMS_LIMIT_M
            or maximum > MAX_LIMIT_M
        ):
            raise ValueError(f"Unacceptable {label} residuals")
    return rigid_transform(
        calibration.get("T_flange_from_camera"), "T_flange_from_camera", 1.0
    )


def compose(calibration, packet):
    """Compose at the camera timestamp using bracketing, verified flange poses.

    The caller must establish clock equivalence and pose verification outside
    this tool. No extrapolation is performed.
    """
    flange_from_camera = validate_calibration(calibration)
    if not isinstance(packet, dict) or not isinstance(packet.get("camera"), dict):
        raise ValueError("A camera timestamp and pose packet are required")  # noqa: TRY004 - invalid JSON
    clock = clock_id(packet.get("clock"))
    verification = packet.get("pose_verification")
    if not isinstance(verification, str) or not verification.strip():
        raise ValueError("An external pose verification reference is required")
    camera = packet["camera"]
    if (
        camera.get("serial") != calibration["serial"]
        or camera.get("camera_frame") != "realsense_optical"
        or clock_id(camera.get("clock")) != clock
    ):
        raise ValueError("Camera serial, frame or clock does not match")
    now = number(packet.get("now_s"), "now_s")
    stamp = number(camera.get("timestamp_s"), "camera timestamp")
    if not 0 <= now - stamp <= MAX_FRAME_AGE_S:
        raise ValueError("Camera frame is stale or in the future")
    poses = packet.get("poses")
    if not isinstance(poses, list) or not poses:
        raise ValueError("At least one verified flange pose is required")
    samples = []
    for pose in poses:
        if not isinstance(pose, dict):
            raise ValueError("Each pose must be an object")  # noqa: TRY004 - invalid JSON
        if (
            pose.get("units") != "m"
            or pose.get("parent_frame") != "piper_base"
            or pose.get("child_frame") != "piper_flange"
            or clock_id(pose.get("clock")) != clock
        ):
            raise ValueError("Pose units, coordinate frames or clock do not match")
        t = number(pose.get("timestamp_s"), "pose timestamp")
        if not 0 <= now - t <= MAX_FRAME_AGE_S:
            raise ValueError("Pose is stale or in the future")
        transform = rigid_transform(
            pose.get("T_base_from_flange"), "T_base_from_flange"
        )
        if samples and t <= samples[-1][0]:
            raise ValueError("Pose timestamps must be strictly increasing")
        samples.append((t, transform))
    exact = [m for t, m in samples if abs(t - stamp) < 1e-9]
    if exact:
        base_from_flange = exact[0]
        bracket = [stamp, stamp]
    else:
        bracketed = [(a, b) for a, b in pairwise(samples) if a[0] < stamp < b[0]]
        if len(bracketed) != 1:
            raise ValueError("Camera timestamp is not bracketed by pose samples")
        (t0, a), (t1, b) = bracketed[0]
        if t1 - t0 > MAX_POSE_GAP_S + 1e-6:
            raise ValueError("Pose interpolation gap exceeds limit")
        base_from_flange = interpolate(a, b, (stamp - t0) / (t1 - t0))
        bracket = [t0, t1]
    transform = rigid_transform(
        base_from_flange @ flange_from_camera, "T_base_from_camera"
    )
    return {
        "schema": "piper.camera_pose.v1",
        "serial": calibration["serial"],
        "units": "m",
        "parent_frame": "piper_base",
        "child_frame": "realsense_optical",
        "clock": clock,
        "timestamp_s": stamp,
        "pose_bracket_s": bracket,
        "pose_verification": verification,
        "calibration_source_sha256": calibration["source_sha256"],
        "frame_age_s": now - stamp,
        "T_base_from_camera": transform.tolist(),
    }


def write_new(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as out:
        out.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("template", help="Print empty wrist calibration points")
    sub.add_parser("pose-template", help="Print an empty timestamped pose packet")
    p = sub.add_parser("calibrate")
    p.add_argument("points", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("compose")
    p.add_argument("calibration", type=Path)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "template":
            print(json.dumps(calibration_template(), indent=2))
        elif args.command == "pose-template":
            print(json.dumps(composition_template(), indent=2))
        elif args.command == "calibrate":
            write_calibration(args.points, args.output, wrist=True)
            print(f"Saved {args.output}")
        else:
            calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
            packet = json.loads(args.packet.read_text(encoding="utf-8"))
            result = compose(calibration, packet)
            write_new(args.output, result)
            print(f"Saved {args.output}")
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Wrist calibration: {exc}\n")


if __name__ == "__main__":
    main()
