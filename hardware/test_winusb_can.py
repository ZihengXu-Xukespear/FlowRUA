"""Synthetic packets for the receive-only Windows backend. Never open a USB device."""

import itertools
import struct
from unittest.mock import patch

import pytest

import winusb_can as w


def packet(ident, echo=0xFFFFFFFF, dlc=8, data=bytes(8)):
    return struct.pack("<IIBBBB", echo, ident, dlc, 0, 0, 0) + data


def read(packets, step=0.005):
    ticks = itertools.count(0, step)
    payloads = iter(packets)
    dev = type("Sensor", (), {"receive": lambda _: next(payloads, None)})()
    with patch.object(w.time, "monotonic", side_effect=lambda: next(ticks)):
        return w.observe(dev, 0.25)


def test_timing():
    pytest.importorskip("can", reason="optional python-can timing solver")
    caps = (0, 48_000_000, 1, 16, 1, 8, 4, 1, 1024, 1)
    assert w.timing(caps) == (1, 12, 2, 1, 3)
    with pytest.raises(ValueError):
        w.timing((*caps[:3], 3, *caps[4:]))


def test_decode_fresh_feedback():
    packets = [
        packet(i, data=struct.pack(">ii", 1250, -3000)) for i in sorted(w.REQUIRED)
    ]
    r = read(packets * 2)
    assert r["complete"] and r["joint_deg"] == [1.25, -3.0] * 3
    assert not read(packets)["complete"]


def test_no_invented_position():
    r = read(
        [
            packet(0x2A5, echo=0),
            packet(0x20000002),
            b"short",
            packet(0x2A5, dlc=7),
            packet(0x802002A1),
        ]
    )
    assert r["joint_deg"] is None and not r["complete"]
    assert r["rx_frames"] == 1 and r["can_error_frames"] == 1
    assert read([])["rx_frames"] == 0
