"""Validate CAN report summaries without accessing devices or services."""

import json
import tempfile
import unittest
from pathlib import Path

from monitor import CAN_REPORT_MAX_AGE, read_can_report


class CanReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "report.json"
        self.report = {
            "checked_at": 1000,
            "rx_frames": 42,
            "complete": True,
            "joint_deg": [0, 1, 2, 3, 4, 5],
            "error": None,
        }

    def write(self, report):
        self.path.write_text(json.dumps(report), encoding="utf-8")

    def test_valid_summary_filters_extra_fields(self):
        self.write(dict(self.report, raw="private"))
        result = read_can_report(self.path, now=1001)
        self.assertEqual(result, dict(self.report, error=False))
        self.assertNotIn("raw", result)

    def test_missing_stale_future_and_malformed(self):
        self.assertIsNone(read_can_report(self.path, now=1001))
        self.write(self.report)
        self.assertIsNone(read_can_report(self.path, now=999))
        self.assertIsNone(read_can_report(self.path, now=1001 + CAN_REPORT_MAX_AGE))
        for content in (b"{", b"[]", b" " * 8193):
            self.path.write_bytes(content)
            self.assertIsNone(read_can_report(self.path, now=1001))

    def test_invalid_required_fields(self):
        for field, value in (
            ("checked_at", float("nan")),
            ("checked_at", True),
            ("rx_frames", -1),
            ("rx_frames", True),
            ("complete", 1),
            ("error", {}),
        ):
            with self.subTest(field=field, value=value):
                self.write(dict(self.report, **{field: value}))
                self.assertIsNone(read_can_report(self.path, now=1001))

    def test_incomplete_and_error_never_claim_complete(self):
        for changes in (
            {"rx_frames": 0},
            {"joint_deg": [1] * 5},
            {"joint_deg": [0, 1, 2, 3, 4, float("inf")]},
            {"joint_deg": [True] * 6},
            {"error": "driver failure"},
        ):
            with self.subTest(changes=changes):
                self.write(dict(self.report, **changes))
                result = read_can_report(self.path, now=1001)
                self.assertFalse(result["complete"])
                self.assertNotIn("driver failure", str(result))


if __name__ == "__main__":
    unittest.main()
