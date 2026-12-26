"""Initialize the AgileX Windows CAN adapter and read PiPER feedback only."""

import argparse
import importlib
import json
import math
import sys
import time
from importlib import metadata

from passive_can import FRAME, REQUIRED, Feedback

BACKEND = "agx_cando"
ENTRY = "agx_cando.bus:AgxCandoBus"
MAX_AGE = 0.3


def load_backend():
    entries = metadata.entry_points()
    if hasattr(entries, "select"):
        matches = list(entries.select(group="can.interface", name=BACKEND))
    else:
        matches = [e for e in entries.get("can.interface", []) if e.name == BACKEND]
    if len(matches) != 1 or matches[0].value != ENTRY:
        raise RuntimeError("Expected the official agx_cando python-can entry point")
    if metadata.version("python-can-agx-cando") != "0.1.0":
        raise RuntimeError("Expected python-can-agx-cando version 0.1.0")
    return importlib.import_module("can")


def add_message(feedback, msg, channel, start_wall, wall_now, mono_now):
    if getattr(msg, "channel", None) != channel:
        raise ValueError("Unexpected CAN channel")
    if (
        not getattr(msg, "is_rx", False)
        or msg.is_extended_id
        or msg.is_remote_frame
        or msg.is_error_frame
        or getattr(msg, "is_fd", False)
    ):
        return
    if msg.arbitration_id not in REQUIRED:
        return
    if msg.dlc != 8 or len(msg.data) != 8:
        raise ValueError("Malformed PiPER feedback")
    stamp = msg.timestamp
    if not isinstance(stamp, (float, int)) or not math.isfinite(stamp) or stamp <= 0:
        raise ValueError("Invalid native receive timestamp")
    if stamp < start_wall or stamp > wall_now:
        raise ValueError("Timestamp predates initialization or is in the future")
    age = wall_now - stamp
    if age > MAX_AGE:
        return
    feedback.add(FRAME.pack(msg.arbitration_id, 8, bytes(msg.data)), mono_now - age)


def receive(
    channel,
    protocol,
    timeout,
    init_adapter,
    *,
    backend=None,
    wall=time.time,
    monotonic=time.monotonic,
):
    if not init_adapter:
        raise ValueError("Explicit --init-adapter is required")
    if type(channel) is not int or not 0 <= channel <= 255:
        raise ValueError("Explicit channel index must be in 0..255")
    if protocol not in ("v2", "v3") or not 0 < timeout <= 30:
        raise ValueError("Invalid protocol or timeout")
    if backend is None:
        if sys.platform != "win32":
            raise RuntimeError("Windows is required for the official adapter")
        backend = load_backend()
    # The plugin stops, configures and starts the controller on construction.
    # No transmit method is called. Normal CAN mode may still acknowledge frames.
    start_wall, start_mono = wall(), monotonic()
    bus = backend.Bus(
        interface=BACKEND,
        channel=channel,
        bitrate=1_000_000,
        local_loopback=False,
        receive_own_messages=False,
        ignore_config=True,
    )
    try:
        feedback = Feedback(MAX_AGE)
        deadline = monotonic() + timeout
        last_stamp = None
        while monotonic() < deadline:
            msg = bus.recv(timeout=min(0.1, max(0, deadline - monotonic())))
            if msg is None:
                continue
            wall_now, mono_now = wall(), monotonic()
            if abs((wall_now - start_wall) - (mono_now - start_mono)) > 0.1:
                raise ValueError("Host wall clock changed during capture")
            stamp = msg.timestamp
            if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
                raise ValueError("Invalid native receive timestamp")
            if last_stamp is not None and stamp < last_stamp:
                raise ValueError("Native receive timestamps moved backwards")
            last_stamp = stamp
            add_message(feedback, msg, channel, start_wall, wall_now, mono_now)
            try:
                result = feedback.snapshot(mono_now, protocol)
            except ValueError:
                continue
            result.update(
                channel=channel,
                timestamp_source="host wall clock at DLL reception",
                controller_initialized=True,
            )
            return result
        raise ValueError("Timed out waiting for complete fresh feedback")
    finally:
        bus.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-adapter",
        action="store_true",
        required=True,
        help="Explicitly allow CAN controller initialization",
    )
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--protocol", choices=("v2", "v3"), required=True)
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                receive(args.channel, args.protocol, args.timeout, args.init_adapter),
                indent=2,
            )
        )
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - report vendor driver errors at CLI boundary
        print(f"CAN diagnostic failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
