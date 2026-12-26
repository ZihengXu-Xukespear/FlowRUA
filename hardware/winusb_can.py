"""Receive-only candleLight / gs_usb diagnostic for the Windows PiPER station.

No bulk OUT pipe, CAN transmit API, firmware request, or robot commands.
Use --init-adapter to configure channel 0 at 1 Mbit/s. Normal CAN mode can ACK.
Protocol reference: Linux drivers/net/can/usb/gs_usb.c. Device handle is exclusive.
"""

import argparse
import collections
import ctypes as ct
import json
import math
import os
import struct
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from passive_can import JOINT_IDS, REQUIRED

GUID = "c15b4308-04d3-11e6-b3ea-6057189e6443"
PATH_PREFIX = r"\\?\usb#vid_1d50&pid_606f&mi_00#"
REPORT = Path(__file__).resolve().parent / ".runtime" / "can_report.json"
U8, U16, U32, H = ct.c_uint8, ct.c_uint16, ct.c_uint32, ct.c_void_p


class Setup(ct.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("kind", U8),
        ("request", U8),
        ("value", U16),
        ("index", U16),
        ("length", U16),
    ]


class Pipe(ct.Structure):
    _fields_ = [("type", U32), ("endpoint", U8), ("max_packet", U16), ("interval", U8)]


def bind(lib, name, restype, *args):
    fn = getattr(lib, name)
    fn.restype = restype
    fn.argtypes = args
    return fn


def check(ok):
    if not ok:
        raise ct.WinError(ct.get_last_error())


def adapter_paths():
    cfg = ct.WinDLL("cfgmgr32", use_last_error=True)
    guid = ct.create_string_buffer(uuid.UUID(GUID).bytes_le)
    length = U32()
    get_size = bind(cfg, "CM_Get_Device_Interface_List_SizeW", U32, H, H, H, U32)
    get_list = bind(cfg, "CM_Get_Device_Interface_ListW", U32, H, H, H, U32, U32)
    if get_size(ct.byref(length), guid, None, 0):
        raise OSError("WinUSB interface lookup failed")
    data = ct.create_unicode_buffer(length.value)
    if get_list(guid, None, data, length.value, 0):
        raise OSError("WinUSB enumeration failed")
    paths = [p for p in data[:].split("\0") if p.lower().startswith(PATH_PREFIX)]
    return paths


def adapter_path():
    paths = adapter_paths()
    if len(paths) != 1:
        raise RuntimeError(
            f"Expected one candleLight CAN interface, found {len(paths)}"
        )
    return paths[0]


class Candle:
    """WinUSB adapter control transfers and bulk IN only."""

    def __enter__(self):
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        usb = ct.WinDLL("winusb", use_last_error=True)
        open_file = bind(
            self.kernel, "CreateFileW", H, ct.c_wchar_p, U32, U32, H, U32, U32, H
        )
        self.close = bind(self.kernel, "CloseHandle", ct.c_int, H)
        init = bind(usb, "WinUsb_Initialize", ct.c_int, H, H)
        self.free = bind(usb, "WinUsb_Free", ct.c_int, H)
        self.transfer = bind(
            usb, "WinUsb_ControlTransfer", ct.c_int, H, Setup, H, U32, H, H
        )
        self.read = bind(usb, "WinUsb_ReadPipe", ct.c_int, H, U8, H, U32, H, H)
        self.policy = bind(usb, "WinUsb_SetPipePolicy", ct.c_int, H, U8, U32, U32, H)
        query = bind(usb, "WinUsb_QueryPipe", ct.c_int, H, U8, U8, H)
        self.handle = H()
        self.file = open_file(adapter_path(), 0xC0000000, 0, None, 3, 0x40000000, None)
        if self.file in (None, H(-1).value):
            raise ct.WinError(ct.get_last_error())
        try:
            check(init(self.file, ct.byref(self.handle)))
            eps = []
            for i in (0, 1):
                pipe = Pipe()
                check(query(self.handle, 0, i, ct.byref(pipe)))
                if pipe.type == 2 and pipe.endpoint & 0x80:
                    eps.append(pipe.endpoint)
            if len(eps) != 1:
                raise RuntimeError("Missing unique CAN bulk IN endpoint")
            self.ep = eps[0]
            delay = U32(70)
            check(self.policy(self.handle, self.ep, 3, 4, ct.byref(delay)))
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args):
        if self.handle.value:
            self.free(self.handle)
        self.close(self.file)

    def ctrl(self, request, value, size, payload=None):
        if payload is not None and (request not in {0, 1, 2} or len(payload) != size):
            raise ValueError("Unsupported adapter setting")
        buf = ct.create_string_buffer(size)
        if payload is not None:
            buf.raw = payload
        packet = Setup(0xC1 if payload is None else 0x41, request, value, 0, size)
        n = U32()
        check(self.transfer(self.handle, packet, buf, size, ct.byref(n), None))
        if n.value != size:
            raise OSError(f"Incomplete gs_usb transfer {request} ({n.value}/{size})")
        return buf.raw

    def receive(self):
        buf = ct.create_string_buffer(64)
        n = U32()
        if not self.read(self.handle, self.ep, buf, len(buf), ct.byref(n), None):
            if ct.get_last_error() == 121:
                return None
            raise ct.WinError(ct.get_last_error())
        return buf.raw[: n.value]

    def mode(self, active):
        self.ctrl(2, 0, 8, struct.pack("<II", int(active), 0))


def timing(caps):
    from can import BitTiming

    _, clock, t1min, t1max, t2min, t2max, sjwmax, brpmin, brpmax, step = caps
    b = BitTiming.from_sample_point(f_clock=clock, bitrate=1_000_000, sample_point=87.5)
    if not (
        b.bitrate == 1_000_000
        and max(t1min, 2) <= b.tseg1 <= t1max
        and t2min <= b.tseg2 <= t2max
        and brpmin <= b.brp <= brpmax
        and step
        and not (b.brp - brpmin) % step
        and sjwmax >= 1
    ):
        raise ValueError("Cannot configure 1 Mbps with reported timing limits")
    return (1, b.tseg1 - 1, b.tseg2, 1, b.brp)


POSE_IDS = (0x2A2, 0x2A3, 0x2A4)
DRIVES = tuple(range(0x261, 0x267))
FEEDBACK = REQUIRED.union(POSE_IDS, DRIVES)


def decode_extra(last, fresh):
    def payload(key):
        return last[key][1]

    pose = None
    if set(POSE_IDS) <= fresh:
        pose = [x / 1000 for i in POSE_IDS for x in struct.unpack(">ii", payload(i))]
    enabled = None
    if set(DRIVES) <= fresh:
        enabled = sum(bool(payload(i)[5] & 64) for i in DRIVES)
    status = payload(0x2A1) if 0x2A1 in fresh else None
    grip = payload(0x2A8) if 0x2A8 in fresh else None
    return {
        "pose_mm_deg": pose,
        "enabled_count": enabled,
        "arm_status": status[1] if status else None,
        "control_mode": status[0] if status else None,
        "teach_status": status[3] if status else None,
        "fault_bits": int.from_bytes(status[6:8], "big") if status else None,
        "gripper_mm": int.from_bytes(grip[:4], "big", signed=True) / 1000
        if grip and grip[7] == 0
        else None,
        "gripper_status": grip[6] if grip else None,
        "gripper_mode": grip[7] if grip else None,
    }


def observe(dev, seconds):
    counts = collections.Counter()
    sizes = collections.Counter()
    last = {}
    errors = 0
    received = 0
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        data = dev.receive()
        if data is None:
            continue
        sizes[len(data)] += 1
        if len(data) not in (20, 24, 64):
            continue
        echo, ident, dlc, channel, flags, _ = struct.unpack_from("<IIBBBB", data)
        if echo != 0xFFFFFFFF or channel != 0 or flags & 2:
            continue
        if ident & 0x20000000:
            errors += 1
            continue
        if dlc > 8 or ident & 0xC0000000 or ident > 0x7FF:
            continue
        received += 1
        counts[ident] += 1
        if ident in FEEDBACK and dlc == 8:
            last[ident] = (
                time.monotonic(),
                data[12:20],
                last.get(ident, (0, None, 0))[2] + 1,
            )
    end = time.monotonic()
    fresh = {i for i, (t, _, n) in last.items() if n >= 2 and 0 <= end - t <= 0.3}
    angles = None
    if set(JOINT_IDS) <= fresh:
        angles = [x / 1000 for i in JOINT_IDS for x in struct.unpack(">ii", last[i][1])]
    return {
        **decode_extra(last, fresh),
        "rx_frames": received,
        "complete": REQUIRED <= fresh,
        "joint_deg": angles,
        "can_error_frames": errors,
        "usb_packet_lengths": dict(sizes),
        "counts": {hex(i): n for i, n in counts.most_common(32)},
        "seconds": round(end - start, 3),
    }


@contextmanager
def open_receiver():
    with Candle() as dev:
        dev.ctrl(0, 1, 4, struct.pack("<I", 0xBEEF))
        channels, sw, hw = struct.unpack("<3xBII", dev.ctrl(5, 1, 12))
        if channels != 0:
            raise ValueError("Expected a single CAN channel")
        caps = struct.unpack("<10I", dev.ctrl(4, 0, 40))
        features, clock = caps[:2]
        values = timing(caps)
        details = {
            "adapter_hw": hw,
            "adapter_fw": sw,
            "clock": clock,
            "features": hex(features),
            "timing": values,
            "bitrate": 1000000,
        }
        dev.mode(False)
        try:
            dev.ctrl(1, 0, 20, struct.pack("<5I", *values))
            dev.mode(True)
            # Do not interpret queued data from a previous adapter session as fresh.
            observe(dev, 0.15)
            yield dev, details
            if features & (1 << 13):
                details["controller_state_rxerr_txerr"] = struct.unpack(
                    "<3I", dev.ctrl(14, 0, 12)
                )
        finally:
            dev.mode(False)


def capture(seconds):
    with open_receiver() as (dev, details):
        details.update(observe(dev, seconds))
    return details


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-adapter", action="store_true", required=True)
    p.add_argument("--seconds", type=float, default=2.5)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if (
        sys.platform != "win32"
        or not math.isfinite(args.seconds)
        or not 0.5 <= args.seconds <= 8
    ):
        p.error("Windows and 0.5 to 8 seconds required")
    if args.worker:
        print(json.dumps(capture(args.seconds)))
        return 0
    report = {"rx_frames": 0, "complete": False, "joint_deg": None, "error": None}
    try:
        child = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--init-adapter",
                "--seconds",
                str(args.seconds),
                "--worker",
            ],
            timeout=args.seconds + 6,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONUTF8": "1"},
            check=False,
        )
        if child.returncode:
            raise RuntimeError(
                child.stderr.strip().splitlines()[-1]
                if child.stderr.strip()
                else "WinUSB capture failed"
            )
        report.update(json.loads(child.stdout))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        report["error"] = (
            "WinUSB timeout"
            if isinstance(exc, subprocess.TimeoutExpired)
            else str(exc)[:150]
        )
    report["checked_at"] = time.time()
    REPORT.parent.mkdir(exist_ok=True)
    temp = REPORT.with_suffix(".tmp")
    temp.write_text(json.dumps(report), encoding="utf-8")
    temp.replace(REPORT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
