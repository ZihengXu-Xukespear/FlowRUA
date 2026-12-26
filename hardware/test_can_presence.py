"""Pure in-memory tests. No vendor driver or physical bus is opened."""

import unittest
from types import SimpleNamespace

from can_presence import main, receive
from passive_can import REQUIRED


class Clock:
    def __init__(self):
        self.t = 1.0

    def monotonic(self):
        return self.t

    def wall(self):
        return 1000 + self.t


class FakeBus:
    def __init__(self, clock, ids, fail=False):
        self.clock = clock
        self.ids = iter(ids)
        self.closed = False
        self.fail = fail

    def recv(self, timeout):
        self.clock.t += min(timeout, 0.01)
        if self.fail:
            raise OSError("simulated driver failure")
        item = next(self.ids, None)
        if item is None:
            return None
        msg = SimpleNamespace(
            channel=0,
            is_rx=True,
            is_extended_id=False,
            is_remote_frame=False,
            is_error_frame=False,
            is_fd=False,
            arbitration_id=item,
            dlc=8,
            data=bytes(8),
            timestamp=self.clock.wall(),
        )
        if item == -1:
            msg.arbitration_id = next(iter(REQUIRED))
            msg.is_rx = False
        return msg

    def shutdown(self):
        self.closed = True


class FakeBackend:
    def __init__(self, bus):
        self.bus = bus
        self.kwargs = None

    def Bus(self, **kwargs):
        self.kwargs = kwargs
        return self.bus


class PresenceTests(unittest.TestCase):
    def run_capture(self, ids, timeout=1, fail=False):
        clock = Clock()
        bus = FakeBus(clock, ids, fail)
        backend = FakeBackend(bus)
        try:
            result = receive(
                0,
                timeout,
                True,
                backend=backend,
                wall=clock.wall,
                monotonic=clock.monotonic,
            )
        finally:
            self.assertTrue(bus.closed)
        return result, backend

    def test_repeated_complete_feedback(self):
        result, backend = self.run_capture(list(REQUIRED) * 2)
        self.assertTrue(result["complete"])
        self.assertEqual(set(result["counts"].values()), {2})
        self.assertFalse(result["motion_authorized"])
        self.assertFalse(result["identity_verified"])
        self.assertEqual(backend.kwargs["bitrate"], 1_000_000)
        self.assertFalse(backend.kwargs["receive_own_messages"])

    def test_timeout_and_ignored_traffic(self):
        result, _ = self.run_capture([-1, 0x123] + list(REQUIRED), timeout=0.2)
        self.assertFalse(result["complete"])
        self.assertEqual(sum(result["counts"].values()), len(REQUIRED))
        self.assertEqual(len(result["missing_or_stale"]), len(REQUIRED))

    def test_closes_on_error(self):
        with self.assertRaises(OSError):
            self.run_capture([], fail=True)

    def test_requires_opt_in_and_valid_parameters_before_open(self):
        backend = FakeBackend(None)
        for channel, timeout, consent in (
            (0, 1, False),
            (-1, 1, True),
            (0, 0, True),
            (0, 31, True),
        ):
            with self.assertRaises(ValueError):
                receive(channel, timeout, consent, backend=backend)
        self.assertIsNone(backend.kwargs)

    def test_cli_requires_opt_in(self):
        with self.assertRaises(SystemExit):
            main(["--channel", "0"])


if __name__ == "__main__":
    unittest.main()
