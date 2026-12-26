"""PiPER task dispatch. Target selection and supervision are always local.

No motor endpoints are exposed over HTTP. A commissioned station, if supplied
by the local operator at service start, owns the CAN link and the only motion
capability. Recording a waypoint or editing a browser field cannot arm it.
"""

import math
import time

from fixed_points import map_observation
from monitor_voice import current_pair
from task_loop import Blocked
from tray_targets import locate
from waypoints import read_sample


def ensure(condition, message):
    if not condition:
        raise Blocked(message)


def observed(sensors, label, calibration):
    pair = current_pair(sensors)
    frame = pair.global_frame
    target = locate(frame).get(label)
    ensure(target is not None, "目标被遮挡或已移出画面")
    mapped = map_observation(target, calibration, frame.serial)
    ensure("base_surface_mm" in mapped, "相机与标定记录不匹配")
    return frame.monotonic, mapped["base_surface_mm"]


def run(label, target, sensors, publish, cancelled, dispatch, station=None):
    solution = getattr(sensors[0], "fixed_solution", None)
    try:
        sample = read_sample(time.time()) if station is None else station.read()
    except (OSError, ValueError, TypeError) as exc:
        raise Blocked("机械臂实时反馈不可用 · " + str(exc)[:80]) from exc
    publish(
        "planning", "正在匹配实测目标和现场动作", {"width_mm": sample["gripper_mm"]}
    )
    ensure(sample["control_mode"] == 1, "当前未处于 CAN 控制模式")
    ensure(sample["enabled_count"] == 6, "当前六轴未全部使能")
    missing = []
    if not solution or solution.get("serial") != sensors[0].serial:
        missing.append("全局相机到基座的标定")
    if station is None or label not in station.programs:
        missing.append("该目标的实测抓取轨迹")
    if missing:
        raise Blocked("已定位目标 · 缺少" + "和".join(missing) + "，未下发动作")
    ensure(solution is station.calibration, "相机标定已更换，现场任务需重新匹配")
    program = station.programs[label]
    ensure(not cancelled(), "任务已撤销")
    # Confirm the target over distinct samples after remote inference and just
    # before handing the local skill its first segment.
    stamp = 0
    for _ in range(3):
        t, point = observed(sensors, label, solution)
        ensure(
            t > stamp
            and math.dist(point, program["surface_mm"]) <= program["tolerance_mm"],
            "目标与实测抓取位置不符或画面未更新",
        )
        stamp = t
        time.sleep(0.075)

    def still_there():
        _, pos = observed(sensors, label, solution)
        ensure(
            math.dist(pos, program["surface_mm"]) <= program["tolerance_mm"],
            "目标已移动",
        )

    ensure(not cancelled(), "任务已撤销")
    station.perform(label, publish, cancelled, dispatch, still_there)
    publish("verify", "根据抬升后的目标高度与夹爪反馈确认抓取")
    # An occluded block is not evidence of a successful grasp.
    seen = 0
    limit = time.monotonic() + 2
    while time.monotonic() < limit:
        if cancelled():
            raise Blocked("验证已中断")
        sample = station.read()
        ensure(station.held(program, sample), "夹持反馈未保持，未确认成功")
        try:
            tick, after = observed(sensors, label, solution)
        except (ValueError, Blocked):
            seen = 0
        else:
            delta = after[2] - point[2]
            if tick > stamp:
                seen = (
                    seen + 1
                    if delta >= program["min_lift_mm"]
                    and math.dist(after[:2], point[:2]) < program["tolerance_mm"] * 2
                    else 0
                )
                stamp = tick
            if seen >= 4:
                return {
                    "success": True,
                    "detail": "夹持状态和连续四帧离桌高度已确认",
                    "metrics": {"lift_mm": delta, "width_mm": sample["gripper_mm"]},
                }
        time.sleep(0.07)
    return {
        "success": False,
        "detail": "已执行，视觉未确认稳定离桌，请检查现场",
        "metrics": {},
    }
