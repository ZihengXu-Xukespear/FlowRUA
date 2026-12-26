import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from passive_can import REQUIRED, Feedback
from windows_feedback import add_message, load_backend, receive


def message(can_id, timestamp=100.05, **overrides):
    data = {
        "channel": 2,
        "is_rx": True,
        "is_extended_id": False,
        "is_remote_frame": False,
        "is_error_frame": False,
        "is_fd": False,
        "arbitration_id": can_id,
        "dlc": 8,
        "data": bytes(8),
        "timestamp": timestamp,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        self.t += 0.001
        return self.t

    def wall(self):
        return 100.0 + self.t


class FakeBus:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.closed = False

    def recv(self, timeout):
        return next(self.messages, None)

    def shutdown(self):
        self.closed = True


class Backend:
    def __init__(self, bus):
        self.bus = bus
        self.options = None

    def Bus(self, **options):
        self.options = options
        return self.bus


class WindowsFeedbackTests(unittest.TestCase):
    def test_requires_explicit_initialization_and_valid_options(self):
        backend = Backend(FakeBus([]))
        for channel, protocol, timeout, init in (
            (2, "v3", 1, False),
            (-1, "v3", 1, True),
            (2, "auto", 1, True),
            (2, "v2", float("nan"), True),
        ):
            with self.assertRaises(ValueError):
                receive(channel, protocol, timeout, init, backend=backend)
        self.assertIsNone(backend.options)

    def test_fresh_complete_feedback_and_shutdown(self):
        clock = Clock()
        bus = FakeBus(message(i) for _ in range(2) for i in sorted(REQUIRED))
        backend = Backend(bus)
        # Every timestamp must be no later than the simulated reception time.
        original_recv = bus.recv

        def recv(timeout):
            msg = original_recv(timeout)
            if msg:
                msg.timestamp = 100.0 + clock.t
            return msg

        bus.recv = recv
        result = receive(
            2,
            "v3",
            1,
            True,
            backend=backend,
            wall=clock.wall,
            monotonic=clock.monotonic,
        )
        self.assertTrue(bus.closed)
        self.assertFalse(result["motion_authorized"])
        self.assertFalse(result["identity_verified"])
        self.assertTrue(result["controller_initialized"])
        self.assertEqual(backend.options["interface"], "agx_cando")
        self.assertEqual(backend.options["bitrate"], 1_000_000)
        self.assertFalse(backend.options["local_loopback"])
        self.assertFalse(backend.options["receive_own_messages"])
        self.assertTrue(backend.options["ignore_config"])

    def test_timestamp_flags_and_channel(self):
        feedback = Feedback()
        for stamp in (0, float("nan"), 99, 101):
            with self.assertRaises(ValueError):
                add_message(feedback, message(0x2A5, stamp), 2, 100, 100.1, 0.1)
        with self.assertRaises(ValueError):
            add_message(feedback, message(0x2A5, channel=1), 2, 100, 100.1, 0.1)
        for flag in ("is_extended_id", "is_remote_frame", "is_error_frame", "is_fd"):
            add_message(feedback, message(0x2A5, **{flag: True}), 2, 100, 100.1, 0.1)
        add_message(feedback, message(0x2A5, is_rx=False), 2, 100, 100.1, 0.1)
        add_message(feedback, message(0x2A5, 100.01), 2, 100, 100.5, 0.5)
        self.assertFalse(feedback.samples)
        with self.assertRaises(ValueError):
            add_message(feedback, message(0x2A5, dlc=2), 2, 100, 100.1, 0.1)

    def test_failures_and_interrupt_close_bus(self):
        for error in (RuntimeError("driver"), KeyboardInterrupt()):
            bus = FakeBus([])

            def fail(timeout, error=error):
                raise error

            bus.recv = fail
            clock = Clock()
            with self.assertRaises(type(error)):
                receive(
                    2,
                    "v2",
                    1,
                    True,
                    backend=Backend(bus),
                    wall=clock.wall,
                    monotonic=clock.monotonic,
                )
            self.assertTrue(bus.closed)

    def test_backward_native_timestamp_closes_bus(self):
        bus = FakeBus([message(0x2A5, 100.001), message(0x2A5, 100.0005)])
        clock = Clock()
        with self.assertRaisesRegex(ValueError, "backwards"):
            receive(
                2,
                "v3",
                1,
                True,
                backend=Backend(bus),
                wall=clock.wall,
                monotonic=clock.monotonic,
            )
        self.assertTrue(bus.closed)

    def test_timeout_closes_bus(self):
        bus, clock = FakeBus([]), Clock()
        with self.assertRaises(ValueError):
            receive(
                2,
                "v2",
                0.01,
                True,
                backend=Backend(bus),
                wall=clock.wall,
                monotonic=clock.monotonic,
            )
        self.assertTrue(bus.closed)

    def test_v3_gripper_mode(self):
        f = Feedback()
        for _ in range(2):
            for can_id in REQUIRED:
                data = (
                    struct.pack(">ihBB", 90000, 0, 0, 1)
                    if can_id == 0x2A8
                    else bytes(8)
                )
                add_message(f, message(can_id, data=data), 2, 100, 100.1, 0.1)
        self.assertEqual(f.snapshot(0.1, "v3")["gripper_mode"], "angle")

    def test_wrong_entry_point_rejected(self):
        entry = SimpleNamespace(name="agx_cando", value="other:Bus")
        entries = SimpleNamespace(select=lambda **kwargs: [entry])
        with (
            patch("windows_feedback.metadata.entry_points", return_value=entries),
            self.assertRaises(RuntimeError),
        ):
            load_backend()


if __name__ == "__main__":
    unittest.main()
