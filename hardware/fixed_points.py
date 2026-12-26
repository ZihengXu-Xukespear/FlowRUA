"""Collect independently measured fixed-camera correspondences. Never authorize motion."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from extrinsics import calibrate, template

ROOT = Path(__file__).resolve().parent / ".runtime" / "calibration"


def triple(values):
    if (
        not isinstance(values, list)
        or len(values) != 3
        or not all(
            type(x) in (float, int) and abs(x) <= 10000 and math.isfinite(x)
            for x in values
        )
    ):
        raise ValueError("请输入有效的三维毫米坐标")
    return [x / 1000.0 for x in values]


def record(payload, serial, folder=ROOT):
    if (
        not isinstance(payload, dict)
        or not isinstance(serial, str)
        or not serial.isdigit()
        or payload.get("serial") != serial
    ):
        raise ValueError("全局相机序列号不匹配")
    pairs = payload.get("pairs")
    if (
        not isinstance(pairs, list)
        or len(pairs) != 9
        or not all(isinstance(v, dict) for v in pairs)
    ):
        raise ValueError("需要 6 个拟合点和 3 个独立验证点")
    rows = [
        {"camera_xyz": triple(r.get("camera_mm")), "base_xyz": triple(r.get("base_mm"))}
        for r in pairs
    ]
    data = template()
    data.update(serial=serial, fit=rows[:6], check=rows[6:])
    result = calibrate(data)
    stamp = datetime.now(UTC)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (serial + "-" + stamp.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("x", encoding="utf8") as f:
        json.dump(
            {"created": stamp.isoformat(), "source": data, "result": result},
            f,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    return {
        "ok": True,
        "check_rms_mm": round(1000 * result["check"]["rms_m"], 3),
        "check_max_mm": round(1000 * result["check"]["max_m"], 3),
    }, result


def map_observation(target, solution, serial):
    """Transform a visible surface sample, not a grasp pose or a tool-center point."""
    if not solution or solution.get("serial") != serial:
        return target
    mat = np.asarray(solution["T_base_from_camera"], dtype=float)
    xyz = mat @ np.array([*triple(target["xyz_mm"]), 1.0])
    return {**target, "base_surface_mm": [round(float(v) * 1000, 1) for v in xyz[:3]]}
