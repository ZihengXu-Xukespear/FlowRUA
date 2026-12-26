"""Receive-only PiPER CAN diagnostic. Does not authorize motion."""

import argparse
import json
import math
import select
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

FRAME = struct.Struct("=IB3x8s")
REQUIRED = frozenset(range(0x2A1, 0x2A9)) - {0x2A2, 0x2A3, 0x2A4}
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
CAN_FLAGS = 0xE0000000
# Linux SO_TIMESTAMPNS_OLD on 64-bit Linux (asm-generic/socket.h).
TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)
TIMESPEC = struct.Struct("@ll")


def validate_link(name, info, sys_root=Path("/sys/class/net")):
    if not name or "/" in name or name in (".", ".."):
        raise ValueError("Invalid interface name")
    if info.get("ifname") != name or "UP" not in info.get("flags", []):
        raise ValueError("Interface is not UP")
    details = info.get("linkinfo", {})
    if details.get("info_kind") != "can":
        raise ValueError("Only physical CAN interfaces are accepted")
    if not (sys_root / name / "device").exists():
        raise ValueError("No physical device in sysfs")
    data = details.get("info_data", {})
    if data.get("bittiming", {}).get("bitrate") != 1_000_000:
        raise ValueError("CAN bitrate must be 1000000")
    if data.get("state") != "ERROR-ACTIVE":
        raise ValueError("CAN controller is not ERROR-ACTIVE")


def inspect_link(name):
    result = subprocess.run(
        ["ip", "-j", "-details", "link", "show", "dev", name],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    links = json.loads(result.stdout)
    if len(links) != 1:
        raise ValueError("Expected exactly one interface")
    validate_link(name, links[0])


class Feedback:
    def __init__(self, max_age=0.3):
        self.max_age = max_age
        self.samples = {}
        self.counts = {}

    def add(self, frame, now):
        if len(frame) != FRAME.size:
            raise ValueError("Malformed CAN frame")
        can_id, length, data = FRAME.unpack(frame)
        if can_id & CAN_FLAGS:
            raise ValueError("Extended, remote or error frame rejected")
        if can_id not in REQUIRED:
            return
        if length != 8:
            raise ValueError("Incomplete feedback frame")
        self.samples[can_id] = (now, data)
        self.counts[can_id] = self.counts.get(can_id, 0) + 1

    def snapshot(self, now, protocol):
        if protocol not in ("v2", "v3"):
            raise ValueError("Unsupported protocol")
        if any(self.counts.get(k, 0) < 2 for k in REQUIRED):
            raise ValueError("Missing repeated feedback")
        times = [self.samples[k][0] for k in REQUIRED]
        if any(now < t or now - t > self.max_age for t in times):
            raise ValueError("Stale feedback")
        if max(times) - min(times) > self.max_age:
            raise ValueError("Feedback is not temporally coherent")
        joints = []
        for can_id in JOINT_IDS:
            joints.extend(struct.unpack(">ii", self.samples[can_id][1]))
        gripper = self.samples[0x2A8][1]
        stroke, effort, status = struct.unpack(">ihB", gripper[:7])
        mode = gripper[7] if protocol == "v3" else 0
        if mode not in (0, 1):
            raise ValueError("Unknown gripper mode")
        return {
            "protocol_declared": protocol,
            "joint_rad": [v * math.pi / 180000 for v in joints],
            "gripper_mode": "width" if mode == 0 else "angle",
            "gripper_width_m": stroke / 1_000_000 if mode == 0 else None,
            "gripper_angle_rad": stroke * math.pi / 180000 if mode == 1 else None,
            "gripper_effort_raw": effort,
            "gripper_status_raw": status,
            "arm_status_hex": self.samples[0x2A1][1].hex(),
            "identity_verified": False,
            "motion_authorized": False,
        }


def arrival_time(ancillary, flags, wall_now, mono_now):
    if flags & socket.MSG_CTRUNC:
        raise ValueError("Truncated timestamp metadata")
    for level, kind, data in ancillary:
        if (
            level == socket.SOL_SOCKET
            and kind == TIMESTAMPNS
            and len(data) == TIMESPEC.size
        ):
            seconds, nanos = TIMESPEC.unpack(data)
            if not 0 <= nanos < 1_000_000_000:
                break
            age = wall_now - (seconds + nanos / 1_000_000_000)
            if 0 <= age <= 0.3:
                return mono_now - age
            break
    raise ValueError("Missing or stale kernel timestamp")


def receive(name, protocol, timeout):
    if sys.platform != "linux":
        raise ValueError("Linux SocketCAN required")
    inspect_link(name)
    if TIMESPEC.size != 16:
        raise ValueError("Only 64-bit Linux timestamp ABI supported")
    feedback = Feedback()
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, 0)
        bus.setsockopt(socket.SOL_SOCKET, TIMESTAMPNS, 1)
        bus.bind((name,))
        while time.monotonic() < deadline:
            ready, _, _ = select.select(
                [bus], [], [], max(0, deadline - time.monotonic())
            )
            if not ready:
                break
            frame, ancillary, flags, _ = bus.recvmsg(
                FRAME.size, socket.CMSG_SPACE(TIMESPEC.size)
            )
            if flags & (socket.MSG_DONTROUTE | socket.MSG_CONFIRM):
                continue
            received = arrival_time(ancillary, flags, time.time(), time.monotonic())
            feedback.add(frame, received)
            try:
                result = feedback.snapshot(time.monotonic(), protocol)
            except ValueError:
                continue
            inspect_link(name)
            return result
    raise ValueError("Timed out waiting for complete fresh feedback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--protocol", required=True, choices=("v2", "v3"))
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()
    if not 0 < args.timeout <= 30:
        parser.error("timeout must be in (0, 30]")
    try:
        print(
            json.dumps(receive(args.interface, args.protocol, args.timeout), indent=2)
        )
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Diagnostic failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
