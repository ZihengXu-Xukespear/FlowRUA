"""One owner for the read-only PiPER feedback link. No CAN transmit calls."""

import argparse
import json
import mmap
import subprocess
import time

from feedback_link import NAME, SIZE, publish
from winusb_can import observe, open_receiver


def watch():
    if (
        b"armrobotua"
        in subprocess.check_output(["tasklist", "/nh", "/fo", "csv"], timeout=6).lower()
    ):
        raise RuntimeError("ArmRobotUA is still running")
    with open_receiver() as (dev, details), mmap.mmap(-1, SIZE, tagname=NAME) as mem:
        first = True
        lost = 0
        while True:
            sample = observe(dev, 0.24)
            sample.update(checked_at=time.time(), live=True, error=None)
            publish(mem, sample)
            if first:
                first = False
                print(json.dumps({**details, **sample}, ensure_ascii=False), flush=True)
            lost = 0 if sample["complete"] else lost + 1
            if lost >= 8:
                raise RuntimeError("Feedback stream lost, released channel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-adapter", action="store_true", required=True)
    parser.parse_args()
    try:
        watch()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
