"""Save measured PiPER poses for offline inspection, with no command transport."""

import json
import math
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import feedback_link

ROOT = Path(__file__).resolve().parent / ".runtime" / "waypoints"
STAGES = ("reference", "above", "grasp")
LOCK = threading.Lock()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_sample(now):
    raw = feedback_link.latest()
    if not raw:
        raise ValueError("缺少实时 CAN 反馈，请确认上位机已退出且接收器在线")
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise TypeError("无效反馈")
    stamp = report.get("checked_at")
    if (
        report.get("live") is not True
        or report.get("complete") is not True
        or report.get("error") is not None
        or not finite(stamp)
        or not 0 <= now - stamp <= 0.5
        or any(
            type(report.get(k)) is not int or report[k] != 0
            for k in ("can_error_frames", "arm_status", "fault_bits", "gripper_mode")
        )
        or type(report.get("gripper_status")) is not int
        or report.get("gripper_status") not in (0, 64, 128, 192)
    ):
        raise ValueError("数据过期、状态异常或夹爪单位不明，未记录")
    for field in ("joint_deg", "pose_mm_deg"):
        values = report.get(field)
        if (
            not isinstance(values, list)
            or len(values) != 6
            or not all(map(finite, values))
        ):
            raise ValueError("六轴或末端反馈不完整，未记录")
    width = report.get("gripper_mm")
    if not finite(width) or not 0 <= width <= 110:
        raise ValueError("夹爪宽度异常，未记录")
    for field, maximum in (
        ("control_mode", 255),
        ("teach_status", 255),
        ("enabled_count", 6),
    ):
        value = report.get(field)
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError("控制状态不完整，未记录")
    return {
        key: report[key]
        for key in (
            "checked_at",
            "joint_deg",
            "pose_mm_deg",
            "gripper_mm",
            "control_mode",
            "teach_status",
            "enabled_count",
            "gripper_status",
        )
    }


def collect():
    start = time.time()
    deadline = time.monotonic() + 2.5
    samples = []
    while time.monotonic() < deadline:
        sample = read_sample(time.time())
        stamp = sample["checked_at"]
        if stamp > start and (not samples or stamp > samples[-1]["checked_at"]):
            if samples and stamp - samples[-1]["checked_at"] > 0.48:
                raise ValueError("采样中断，未记录")
            samples.append(sample)
            if len(samples) >= 4 and stamp - samples[0]["checked_at"] >= 0.6:
                return samples
        time.sleep(0.04)
    raise ValueError("没有收到足够的新反馈，未记录")


def summarize(samples):
    first = samples[0]
    for field in ("control_mode", "teach_status", "enabled_count", "gripper_status"):
        if any(s[field] != first[field] for s in samples):
            raise ValueError("采集时状态发生变化，未记录")
    for field, limits in (
        ("joint_deg", [0.2] * 6),
        ("pose_mm_deg", [1.0] * 3 + [0.5] * 3),
        ("gripper_mm", [0.5]),
    ):
        for i, limit in enumerate(limits):
            values = [
                s[field] if field == "gripper_mm" else s[field][i] for s in samples
            ]
            if max(values) - min(values) > limit:
                raise ValueError("关节、末端或夹爪尚未稳定，未记录")
    return samples[-1]


def record(stage, sensors, folder=ROOT):
    from monitor_voice import current_pair
    from tray_targets import locate

    if stage not in STAGES:
        raise ValueError("未知采集项")
    if not LOCK.acquire(blocking=False):
        raise ValueError("正在记录另一组位姿")
    try:
        samples = collect()
        pose = summarize(samples)
        pair = current_pair(sensors)
        frame = pair.global_frame
        if abs(time.monotonic() - frame.monotonic) > 0.25:
            raise ValueError("相机画面已过期，未记录")
        target = locate(frame).get("PICK_BLUE")
        if stage == "reference" and target is None:
            raise ValueError("请确保全局视角能看到蓝块，再记录参考位")
        data = {
            "stage": stage,
            "label": "PICK_BLUE",
            "observation_only": True,
            "global_serial": frame.serial,
            "wrist_serial": pair.wrist_frame.serial,
            "blue_global_camera": target,
            "samples": samples,
        }
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(exist_ok=True, parents=True)
        file = folder / f"{stamp}-{stage}.json"
        with file.open("x", encoding="utf-8") as output:
            json.dump(data, output, allow_nan=False, indent=2)
        return {
            "ok": True,
            "stage": stage,
            "samples": len(samples),
            "filename": file.name,
            "joint_deg": pose["joint_deg"],
            "gripper_mm": pose["gripper_mm"],
            "motion_sent": False,
        }
    finally:
        LOCK.release()
