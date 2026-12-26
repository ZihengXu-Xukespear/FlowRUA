"""Decode one receive-only PiPER snapshot. No robot transmit API is exposed.

Definitions follow agilexrobotics/piper_sdk at
b847e5393a7ce6ff8508d713eca7bdd3a42421b4, msg_v2/feedback and msg_v3/feedback.
0x2A1 byte 6 carries joint-limit flags, byte 7 carries communication flags.
V3 changes MOVE_M from 0x04 to 0x06 and adds the gripper angle mode.
"""

import argparse
import json
import math
import sys

from windows_feedback import receive

CONTROL = [
    "待机",
    "CAN 指令控制",
    "示教",
    "以太网控制",
    "Wi-Fi 控制",
    "遥控器控制",
    "联动示教输入",
    "离线轨迹",
]
STATUS = [
    "正常",
    "急停",
    "无解",
    "奇异点",
    "目标角度超限",
    "关节通信异常",
    "关节抱闸未打开",
    "碰撞",
    "拖动示教超速",
    "关节状态异常",
    "其他异常",
    "示教记录",
    "示教执行",
    "示教暂停",
    "主控 NTC 过温",
    "释放电阻 NTC 过温",
]
TEACHING = [
    "关闭",
    "开始记录",
    "停止记录",
    "执行轨迹",
    "暂停执行",
    "继续执行",
    "终止执行",
    "运动到轨迹起点",
]
GRIP_FAULTS = ["欠压", "电机过温", "驱动过流", "驱动过温", "传感器异常", "驱动错误"]


def named(value, names):
    return (
        names.get(value, f"未知 0x{value:02X}")
        if isinstance(names, dict)
        else (names[value] if value < len(names) else f"未知 0x{value:02X}")
    )


def number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} 必须为有限数值")
    return float(value)


def decode(snapshot):
    """Pure presentation layer. Identity and permission remain unverified."""
    protocol = snapshot.get("protocol_declared")
    if protocol not in ("v2", "v3"):
        raise ValueError("必须显式声明 v2 或 v3")
    raw = snapshot.get("arm_status_hex")
    if not isinstance(raw, str) or len(raw) != 16:
        raise ValueError("机械臂状态必须为 8 字节十六进制")
    payload = bytes.fromhex(raw)
    if len(payload) != 8:
        raise ValueError("机械臂状态长度不符")
    joints = snapshot.get("joint_rad")
    if not isinstance(joints, (list, tuple)) or len(joints) != 6:
        raise ValueError("必须有六个关节角")
    joints = [number(q, "关节角") for q in joints]
    grip = snapshot.get("gripper_status_raw")
    effort = snapshot.get("gripper_effort_raw")
    if type(grip) is not int or not 0 <= grip <= 255:
        raise ValueError("夹爪状态不是 uint8")
    if type(effort) is not int or not -32768 <= effort <= 32767:
        raise ValueError("夹爪力矩不是 int16")
    mode = snapshot.get("gripper_mode")
    if mode not in ("width", "angle") or (protocol == "v2" and mode != "width"):
        raise ValueError("夹爪模式与声明协议不符")
    field = "gripper_width_m" if mode == "width" else "gripper_angle_rad"
    grip_value = number(snapshot.get(field), field)
    inactive = "gripper_angle_rad" if mode == "width" else "gripper_width_m"
    if snapshot.get(inactive) is not None:
        raise ValueError("夹爪模式包含冲突数值")
    movements = {0: "MOVE_P", 1: "MOVE_J", 2: "MOVE_L", 3: "MOVE_C", 5: "MOVE_CPV"}
    movements[4 if protocol == "v2" else 6] = "MOVE_M"
    unknown = []
    for label, value, table in (
        ("控制模式", payload[0], CONTROL),
        ("机械臂状态", payload[1], STATUS),
        ("运动模式", payload[2], movements),
        ("示教状态", payload[3], TEACHING),
        ("到位状态", payload[4], ["到达指定点位", "未到达指定点位"]),
    ):
        if named(value, table).startswith("未知"):
            unknown.append(label)
    reserved = (payload[6] | payload[7]) & 0xC0
    if reserved:
        unknown.append("故障码保留位非零")
    limits = [j + 1 for j in range(6) if payload[6] & (1 << j)]
    comm = [j + 1 for j in range(6) if payload[7] & (1 << j)]
    faults = [name for bit, name in enumerate(GRIP_FAULTS) if grip & (1 << bit)]
    return {
        "protocol_declared": protocol,
        "arm": {
            "raw_hex": raw.lower(),
            "control_mode": named(payload[0], CONTROL),
            "status": named(payload[1], STATUS),
            "status_code": payload[1],
            "motion_mode": named(payload[2], movements),
            "teaching": named(payload[3], TEACHING),
            "target_reached": payload[4] == 0 if payload[4] <= 1 else None,
            "trajectory_index": payload[5],
            "error_code_hex": f"0x{int.from_bytes(payload[6:], 'big'):04X}",
            "joint_limit_faults": limits,
            "joint_communication_faults": comm,
        },
        "joints_rad": joints,
        "joints_deg": [math.degrees(q) for q in joints],
        "gripper": {
            "mode": mode,
            "value": grip_value,
            "unit": "m" if mode == "width" else "rad",
            "torque_nm": effort * 0.001,
            "enabled": bool(grip & 64),
            "homed_or_previously_homed": bool(grip & 128),
            "faults": faults,
            "status_raw": grip,
        },
        "unknown_fields": unknown,
        "fault_indicated": bool(
            limits or comm or faults or (payload[1] not in (0, 11, 12, 13))
        ),
        "identity_verified": False,
        "motion_authorized": False,
        "arm_motor_enable_verified": False,
        "notes": [
            "协议由调用者声明，尚未验证设备身份及固件。",
            "六轴电机使能反馈未包含在该快照中。",
            "到位标志是控制器反馈，不证明机械臂静止或允许运动。",
            "本次只接收反馈。USB-CAN 控制器会初始化，普通 CAN 模式可能产生 ACK。",
        ],
    }


def summary(report):
    arm, grip = report["arm"], report["gripper"]
    position = (
        "到位"
        if arm["target_reached"] is True
        else "未到位"
        if arm["target_reached"] is False
        else "未知"
    )
    value = (
        grip["value"] * 1000 if grip["mode"] == "width" else math.degrees(grip["value"])
    )
    unit = "mm" if grip["mode"] == "width" else "deg"
    angles = "、".join(f"J{i} {q:.2f}°" for i, q in enumerate(report["joints_deg"], 1))
    rows = [
        f"已取得 {report['protocol_declared'].upper()} 接收快照，运动控制保持禁用。",
        f"机械臂为{arm['status']}，控制模式为{arm['control_mode']}，反馈模式为{arm['motion_mode']}。",
        f"示教状态为{arm['teaching']}，控制器报告{position}，轨迹点序号 {arm['trajectory_index']}。",
        f"故障码 {arm['error_code_hex']}。角度超限关节 {arm['joint_limit_faults']}，通信异常关节 {arm['joint_communication_faults']}。",
        angles,
        f"夹爪数值 {value:.3f} {unit}，反馈力矩 {grip['torque_nm']:.3f} N·m。",
        f"夹爪驱动{'已使能' if grip['enabled'] else '未使能'}，回零或历史回零标志为 {grip['homed_or_previously_homed']}。",
        "夹爪故障为" + ("、".join(grip["faults"]) or "无已知故障位") + "。",
    ]
    if report["unknown_fields"]:
        rows.append("存在未解释字段，" + "、".join(report["unknown_fields"]) + "。")
    return "\n".join(rows + report["notes"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="只接收 PiPER 反馈并显示中文摘要")
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--protocol", choices=("v2", "v3"), required=True)
    parser.add_argument("--init-adapter", action="store_true", required=True)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--json", action="store_true", help="输出结构化报告")
    args = parser.parse_args(argv)
    try:
        result = decode(
            receive(args.channel, args.protocol, args.timeout, args.init_adapter)
        )
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            if args.json
            else summary(result)
        )
    except KeyboardInterrupt:
        print("接收已中断。", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - vendor errors are reported at the CLI boundary
        print(f"接收反馈失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
