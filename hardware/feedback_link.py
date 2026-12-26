"""Local Windows shared memory for telemetry only. A missing writer yields no sample."""

import json
import mmap
import os
import struct
import time

NAME = r"Local\PiPER-RUA-Feedback-v1"
SIZE = 8192
HEADER = struct.Struct("<QI")


def publish(memory, data):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    if not 0 < len(payload) <= SIZE - HEADER.size:
        raise ValueError("Unexpected feedback payload size")
    memory[: HEADER.size] = bytes(HEADER.size)
    memory[HEADER.size : HEADER.size + len(payload)] = payload
    memory[: HEADER.size] = HEADER.pack(time.monotonic_ns(), len(payload))


def read(memory):
    before = memory[: HEADER.size]
    tick, length = HEADER.unpack(before)
    if (
        not tick
        or not 0 <= time.monotonic_ns() - tick < 1_000_000_000
        or not 0 < length <= SIZE - HEADER.size
    ):
        return None
    payload = memory[HEADER.size : HEADER.size + length]
    return payload if memory[: HEADER.size] == before else None


def latest():
    if os.name != "nt":
        return None
    with mmap.mmap(-1, SIZE, tagname=NAME) as mem:
        return read(mem)
