"""Check for repeated PiPER feedback IDs without transmitting CAN commands.

The Windows vendor driver initializes the controller on open. Normal CAN mode
may acknowledge traffic. This check does not establish identity or motion safety.
"""

import argparse
import json
import math
import sys
import time

from passive_can import REQUIRED
from windows_feedback import BACKEND, MAX_AGE, load_backend


def receive(
    channel,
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
        raise ValueError("Channel must be an integer in 0..255")
    if not isinstance(timeout, (int, float)) or not 0 < timeout <= 30:
        raise ValueError("Timeout must be in (0, 30]")
    if backend is None:
        if sys.platform != "win32":
            raise RuntimeError("Windows is required for the official adapter")
        backend = load_backend()

    start_wall = wall()
    start = monotonic()
    bus = backend.Bus(
        interface=BACKEND,
        channel=channel,
        bitrate=1_000_000,
        local_loopback=False,
        receive_own_messages=False,
        ignore_config=True,
    )
    counts = {key: 0 for key in REQUIRED}
    latest = {}
    try:
        deadline = monotonic() + timeout
        while (remaining := deadline - monotonic()) > 0:
            msg = bus.recv(timeout=min(0.1, remaining))
            if msg is None:
                continue
            if getattr(msg, "channel", None) != channel:
                raise ValueError("Unexpected CAN channel")
            if (
                not getattr(msg, "is_rx", False)
                or msg.is_extended_id
                or msg.is_remote_frame
                or msg.is_error_frame
                or getattr(msg, "is_fd", False)
                or msg.arbitration_id not in REQUIRED
            ):
                continue
            stamp = msg.timestamp
            now_wall, now = wall(), monotonic()
            if abs((now_wall - start_wall) - (now - start)) > 0.1:
                raise ValueError("Host wall clock changed during capture")
            if (
                msg.dlc != 8
                or len(msg.data) != 8
                or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp)
                or stamp < start_wall
                or stamp > now_wall
            ):
                continue
            age = now_wall - stamp
            if age > MAX_AGE:
                continue
            key = msg.arbitration_id
            counts[key] += 1
            latest[key] = now - age
            if all(counts[k] >= 2 for k in REQUIRED) and all(
                now - latest[k] <= MAX_AGE for k in REQUIRED
            ):
                break
        now = monotonic()
        missing = [
            k
            for k in sorted(REQUIRED)
            if counts[k] < 2 or now - latest.get(k, float("-inf")) > MAX_AGE
        ]
        return {
            "channel": channel,
            "counts": {f"0x{k:03X}": counts[k] for k in sorted(REQUIRED)},
            "missing_or_stale": [f"0x{k:03X}" for k in missing],
            "complete": not missing,
            "elapsed_seconds": round(now - start, 3),
            "identity_verified": False,
            "motion_authorized": False,
        }
    finally:
        bus.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-adapter",
        action="store_true",
        required=True,
        help="Explicitly allow controller initialization",
    )
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args(argv)
    try:
        result = receive(args.channel, args.timeout, args.init_adapter)
        print(json.dumps(result, indent=2))
        return 0 if result["complete"] else 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - report driver errors at CLI boundary
        print(f"CAN diagnostic failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
