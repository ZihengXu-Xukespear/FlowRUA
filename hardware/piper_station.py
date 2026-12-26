"""On-site, supervised playback of commissioned PiPER programs only.

This module never generates a route, resumes an interrupted job, changes
modes, writes a zero or enables a drive. The station operator supplies a
locally validated program at process startup. Never infer one from camera
coordinates or automatically turn browser captures into machine programs.
"""

import json
import math
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from extrinsics import calibrate
from feedback_link import latest
from task_loop import PICKS, Blocked
from task_real import ensure
from waypoints import finite


def vector(value, n):
    return isinstance(value, list) and len(value) == n and all(map(finite, value))


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def validate_program(p, bounds):
    ensure(isinstance(p, dict) and vector(p.get("surface_mm"), 3), "缺少实测可见表面点")
    ensure(vector(p.get("start_deg"), 6), "缺少实测起始姿态")
    for key in (
        "tolerance_mm",
        "min_lift_mm",
        "open_mm",
        "closed_mm",
        "held_mm",
        "force_n",
        "min_force_n",
    ):
        ensure(finite(p.get(key)), "缺少实测参数 " + key)
    ensure(
        0 < p["tolerance_mm"] <= 5 and 20 <= p["min_lift_mm"] <= 150,
        "目标误差或抬升阈值不合理",
    )
    ensure(
        0 < p["min_force_n"] <= p["force_n"] <= 1
        and 0 <= p["closed_mm"] < p["held_mm"] - 3
        and p["held_mm"] + 5 < p["open_mm"] <= 70,
        "夹爪行程或力不符合已支持范围",
    )
    prev = p["start_deg"]
    for phase in ("approach_deg", "lift_deg"):
        path = p.get(phase)
        ensure(
            isinstance(path, list) and 1 <= len(path) <= 1500,
            "缺少该阶段的完整实测轨迹",
        )
        for q in [prev, *path]:
            ensure(
                vector(q, 6)
                and all(lo <= x <= hi for x, (lo, hi) in zip(q, bounds, strict=True)),
                "轨迹超出标准版关节限位",
            )
            ensure(
                distance(q, prev) <= 0.5,
                "轨迹不连续，不能用少量静止点代替现场验证过的完整轨迹",
            )
            prev = q


def check_geometry(p, tcp):
    """Cross-check the taught grasp and lift against the measured contact center."""
    from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
    from pyAgxArm.utiles.tf import pose6_to_T16

    mdh = get_mdh("piper")

    def center(q):
        tf = pose6_to_T16(fk_from_mdh(mdh, [math.radians(x) for x in q]))
        return [
            1000 * tf[i + 3] + sum(tf[i + j] * tcp[j] for j in range(3))
            for i in (0, 4, 8)
        ]

    grip = center(p["approach_deg"][-1])
    lift = center(p["lift_deg"][-1])
    target = p["surface_mm"]
    ensure(
        math.dist(grip[:2], target[:2]) <= p["tolerance_mm"]
        and 0 < target[2] - grip[2] < p["held_mm"],
        "抓取中心和现场目标不匹配",
    )
    ensure(
        lift[2] - grip[2] >= p["min_lift_mm"]
        and math.dist(lift[:2], grip[:2]) <= p["tolerance_mm"],
        "轨迹不符合垂直抬升要求",
    )


def load_profile(file, serials):
    data = json.loads(Path(file).read_text(encoding="utf-8-sig"))
    from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET_DEG

    ensure(
        data["schema"] == "piper.commissioned.v1" and data["serials"] == list(serials),
        "现场设备与程序不匹配",
    )
    ensure(
        data["robot"] == "piper"
        and data["firmware"] == "S-V1.9-0"
        and data["hardware"] == "H-V1.2-1",
        "实机型号或版本不符",
    )
    ensure(
        isinstance(data["commissioning_record"], str)
        and data["commissioning_record"].strip()
        and vector(data["tcp_mm_deg"], 6)
        and 0 < math.dist(data["tcp_mm_deg"][:3], [0] * 3) < 300,
        "缺少现场核准记录或 TCP",
    )
    calibration = calibrate(data["calibration_source"])
    ensure(calibration["serial"] == serials[0], "全局相机序列号不匹配")
    programs = data["programs"]
    ensure(
        isinstance(programs, dict) and programs and set(programs) <= set(PICKS),
        "未知轨迹类型",
    )
    limits = ROBOT_JOINT_LIMIT_PRESET_DEG["piper"]
    bounds = [limits[f"joint{i}"] for i in range(1, 7)]
    for p in programs.values():
        validate_program(p, bounds)
        check_geometry(p, data["tcp_mm_deg"])
        ensure(
            1000 * calibration["check"]["max_m"] < p["tolerance_mm"],
            "标定独立验证误差过大",
        )
    return calibration, programs


def code(item):
    return getattr(item, "value", item)


class Station:
    def __init__(self, arm, hand, calibration, programs):
        self.arm = arm
        self.hand = hand
        self.calibration = calibration
        self.programs = programs
        self.lock = threading.RLock()
        self.closed = False
        self.used = False
        self.last_ui = 0.0

    def read(self):
        with self.lock:
            ensure(not self.closed, "现场执行服务已关闭")
            a = self.arm
            s = a.get_arm_status()
            j = a.get_joint_angles()
            g = self.hand.get_gripper_status()
            f = a.get_flange_pose()
            drives = [a.get_driver_states(i) for i in range(1, 7)]
            # The public SDK aggregates the last pair even if the first pair
            # is absent. Require each source frame independently on this SDK.
            chunks = [
                getattr(a._parser, k, None)
                for k in (
                    "joint_12",
                    "joint_34",
                    "joint_56",
                    "end_pose_xy",
                    "end_pose_zrx",
                    "end_pose_ryrz",
                )
            ]
            now = time.time()
            ensure(
                all(
                    m is not None and 0 <= now - m.timestamp < 0.15
                    for m in [s, j, g, f, *chunks, *drives]
                ),
                "现场 CAN 反馈丢失或过期",
            )
            state = s.msg
            ensure(
                code(state.ctrl_mode) == 1
                and code(state.mode_feedback) == 1
                and code(state.teach_status) in (0, 2)
                and code(state.arm_status) == 0
                and not any(vars(state.err_status).values()),
                "当前未处于正常 CAN 关节模式",
            )
            for motor in [*drives, g]:
                flags = motor.msg.foc_status
                ensure(
                    flags.driver_enable_status
                    and not any(
                        v
                        for k, v in vars(flags).items()
                        if k not in ("driver_enable_status", "homing_status")
                    ),
                    "驱动器或夹爪状态不正常",
                )
            ensure(
                g.msg.mode == "width" and finite(g.msg.value) and finite(g.msg.force),
                "夹爪反馈异常",
            )
            q = [math.degrees(v) for v in j.msg]
            pose = [1000 * v for v in f.msg[:3]] + [math.degrees(v) for v in f.msg[3:]]
            ensure(vector(q, 6) and vector(pose, 6), "实测关节或法兰数据异常")
            return {
                "checked_at": min(m.timestamp for m in [s, g, *chunks]),
                "joint_deg": q,
                "pose_mm_deg": pose,
                "gripper_mm": g.msg.value * 1000,
                "force_n": abs(g.msg.force),
                "control_mode": 1,
                "arm_status": 0,
                "teach_status": code(state.teach_status),
                "at_goal": code(state.motion_status) == 0,
                "enabled_count": 6,
                "fault_bits": 0,
                "live": True,
                "complete": True,
                "error": False,
                "feedback_hz": s.hz,
            }

    def held(self, p, sample):
        return (
            abs(sample["gripper_mm"] - p["held_mm"]) <= 2
            and sample["force_n"] >= p["min_force_n"]
        )

    def perform(self, label, publish, cancelled, dispatch, still_there):
        p = self.programs[label]
        ensure(not self.used, "已运行过现场程序，需要在现场重新核准起点")

        def read():
            ensure(
                not cancelled() and time.monotonic() - self.last_ui < 2,
                "操作页面已离线或任务已取消，后续步骤已撤销",
            )
            return self.read()

        def wait_for(condition, phase, detail, timeout):
            deadline = time.monotonic() + timeout
            stamp = time.time()
            count = 0
            while time.monotonic() < deadline:
                time.sleep(0.03)
                r = read()
                if r["checked_at"] <= stamp:
                    continue
                stamp = r["checked_at"]
                publish(
                    phase,
                    detail,
                    {"width_mm": r["gripper_mm"], "force_n": r["force_n"]},
                )
                count = count + 1 if condition(r) else 0
                if count >= 3:
                    return
            raise Blocked("未收到连续到位反馈，已停止后续下发，现场运动状态需核实")

        def send(fn):
            def checked():
                with self.lock:
                    ensure(not self.closed, "现场服务已关闭")
                    self.used = True
                    fn()

            dispatch(checked)

        def reached(r, q):
            return r["at_goal"] and distance(q, r["joint_deg"]) < 0.15

        q = p["start_deg"]
        initial = read()
        ensure(
            reached(initial, q) and abs(initial["gripper_mm"] - p["open_mm"]) <= 1,
            "当前位置或夹爪开度与现场核准起点不符，不自动回零",
        )
        for phase in ("approach", "lift"):
            path = p[phase + "_deg"]
            for i, goal in enumerate(path):
                msg = (
                    "接近目标" if phase == "approach" else "向上抬升"
                ) + f" · {i + 1}/{len(path)}"
                if phase == "approach":
                    still_there()
                now = read()
                ensure(
                    reached(now, q) and distance(goal, now["joint_deg"]) <= 0.65,
                    "关节偏离实测路径",
                )
                if phase == "lift":
                    ensure(self.held(p, now), "夹持反馈已丢失")
                else:
                    ensure(abs(now["gripper_mm"] - p["open_mm"]) <= 1, "夹爪未保持张开")
                publish(phase, msg)
                send(
                    lambda point=goal: self.arm.move_j([math.radians(x) for x in point])
                )
                wait_for(
                    lambda r, point=goal, stage=phase: (
                        reached(r, point) and (stage != "lift" or self.held(p, r))
                    ),
                    phase,
                    msg,
                    1.5,
                )
                q = goal
            if phase == "approach":
                still_there()
                ensure(reached(read(), q), "夹取前位置发生变化")
                publish("grasp", "夹取目标并核对宽度和力反馈")
                send(
                    lambda: self.hand.move_gripper_m(
                        value=p["closed_mm"] / 1000, force=p["force_n"]
                    )
                )
                wait_for(
                    lambda r, point=q: reached(r, point) and self.held(p, r),
                    "grasp",
                    "等待稳定夹持",
                    2,
                )


@contextmanager
def commissioned(file, serials):
    """Exclusive CAN ownership. No recovery, homing, enabling or mode change."""
    calibration, programs = load_profile(file, serials)
    import pyAgxArm as sdk

    ensure(
        latest() is None
        and b"armrobotua"
        not in subprocess.check_output(
            ["tasklist", "/nh", "/fo", "csv"], timeout=6
        ).lower(),
        "CAN 已有接收器或上位机",
    )
    arm = sdk.AgxArmFactory.create_arm(
        sdk.create_agx_arm_config(
            robot="piper",
            interface="agx_cando",
            channel="0",
            firmeware_version=sdk.PiperFW.V189,
        )
    )
    hand = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
    arm.set_auto_set_motion_mode_enabled(False)
    arm.set_joint_limits_enabled(True)
    ensure(
        not arm.get_auto_set_motion_mode_enabled() and arm.get_joint_limits_enabled(),
        "SDK 未满足现场运行设置",
    )
    station = Station(arm, hand, calibration, programs)
    try:
        arm.connect()
        time.sleep(0.35)
        fw = arm.get_firmware(timeout=1.5)
        ensure(
            fw
            and fw["software_version"] == "S-V1.9-0"
            and fw["hardware_version"] == "H-V1.2-1",
            "控制器固件不匹配",
        )
        station.read()
        yield station
    finally:
        with station.lock:
            station.closed = True
            arm.disconnect()
