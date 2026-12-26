"""Record existing PiPER feedback for inspection. This never opens a motor interface."""

import argparse
import json
import math
import time
from pathlib import Path

from waypoints import read_sample

STATE = ("control_mode", "teach_status", "enabled_count", "gripper_status")
# Diagnostic thresholds only. These do not validate a robot trajectory.
LIMITS = {
    "joint_deg_s": 360.0,
    "position_mm_s": 1000.0,
    "orientation_deg_s": 720.0,
    "gripper_mm_s": 300.0,
}
MAX_GAP = 0.48


def discontinuity(previous, current):
    dt = current["checked_at"] - previous["checked_at"]
    if dt < 0:
        return "反馈时间倒退"
    if dt > MAX_GAP:
        return "反馈采样间隔过长"
    if dt == 0:
        return "同一时间戳的反馈发生跳变" if current != previous else None
    checks = (
        (
            previous["joint_deg"],
            current["joint_deg"],
            LIMITS["joint_deg_s"],
            2.0,
            False,
        ),
        (
            previous["pose_mm_deg"][:3],
            current["pose_mm_deg"][:3],
            LIMITS["position_mm_s"],
            3.0,
            False,
        ),
        (
            previous["pose_mm_deg"][3:],
            current["pose_mm_deg"][3:],
            LIMITS["orientation_deg_s"],
            3.0,
            True,
        ),
        (
            [previous["gripper_mm"]],
            [current["gripper_mm"]],
            LIMITS["gripper_mm_s"],
            2.0,
            False,
        ),
    )
    for before, after, rate, slack, angular in checks:
        for a, b in zip(before, after, strict=True):
            delta = abs((b - a + 180) % 360 - 180) if angular else abs(b - a)
            if delta > rate * dt + slack:
                return "反馈数值跳变"
    return None


def collect(seconds, *, read=read_sample, clock=time):
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0 < seconds <= 600
    ):
        raise ValueError("采集时长必须大于 0 且不超过 600 秒")
    start = clock.monotonic()
    samples = []
    changes = 0
    error = None
    while clock.monotonic() - start < seconds:
        now = clock.time()
        try:
            sample = read(now)
        except (ValueError, TypeError, OSError) as exc:
            error = str(exc) or type(exc).__name__
            break
        if samples:
            previous = samples[-1]
            error = discontinuity(previous, sample)
            if error:
                break
            if sample["checked_at"] == previous["checked_at"]:
                if now - sample["checked_at"] > MAX_GAP:
                    error = "反馈采样间隔过长"
                    break
                clock.sleep(0.02)
                continue
            if any(previous[k] != sample[k] for k in STATE):
                changes += 1
        samples.append(sample)
        clock.sleep(0.02)
    if not error and len(samples) < 2:
        error = "反馈样本不足"
    return {
        "schema": "piper.feedback.observation.v1",
        "observation_only": True,
        "complete": error is None,
        "error": error,
        "requested_seconds": seconds,
        "elapsed_seconds": round(clock.monotonic() - start, 4),
        "max_gap_seconds": MAX_GAP,
        "diagnostic_limits": dict(LIMITS),
        "state_changes": changes,
        "samples": samples,
    }


def save(path, result):
    # Exclusive creation protects previous observations from being overwritten.
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=float, required=True, help="采集时长，最多 600 秒"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="新建的观测 JSON 文件"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出文件已存在，请选择新文件名")
    try:
        result = collect(args.seconds)
        save(args.output, result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"已保存 {len(result['samples'])} 个观测样本至 {args.output}")
    if not result["complete"]:
        print("采集未完成：" + str(result["error"]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
