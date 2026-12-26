"""No adapter is opened. Verify decoding and bounded receive delegation."""

import math
from unittest.mock import Mock, patch

import pytest

import feedback_report as report
from windows_feedback import receive


def data(**updates):
    value = {
        "protocol_declared": "v3",
        "arm_status_hex": "0100060001080120",
        "joint_rad": [math.pi / 2, 0, -0.5, 0, 0, 0],
        "gripper_mode": "width",
        "gripper_width_m": 0.035,
        "gripper_angle_rad": None,
        "gripper_effort_raw": -500,
        "gripper_status_raw": 192,
    }
    return dict(value, **updates)


def test_decode_byte_order_and_grip_nonfault_bits():
    r = report.decode(data())
    assert r["arm"]["joint_limit_faults"] == [1]
    assert r["arm"]["joint_communication_faults"] == [6]
    assert r["arm"]["motion_mode"] == "MOVE_M"
    assert r["arm"]["target_reached"] is False
    assert r["joints_deg"][0] == pytest.approx(90)
    assert r["gripper"]["torque_nm"] == -0.5
    assert r["gripper"]["faults"] == []
    assert r["gripper"]["enabled"] and r["gripper"]["homed_or_previously_homed"]
    assert not r["motion_authorized"] and not r["arm_motor_enable_verified"]
    assert "J1 90.00°" in report.summary(r)


def test_protocol_specific_mode_and_unknown_values():
    r = report.decode(data(protocol_declared="v2", arm_status_hex="0100040000000000"))
    assert r["arm"]["motion_mode"] == "MOVE_M"
    r = report.decode(data(arm_status_hex="09070409FE00C080"))
    assert r["arm"]["status"] == "碰撞"
    assert r["arm"]["target_reached"] is None
    assert len(r["unknown_fields"]) == 5
    assert r["fault_indicated"]


def test_angle_mode_and_each_gripper_fault():
    r = report.decode(
        data(
            gripper_mode="angle",
            gripper_width_m=None,
            gripper_angle_rad=math.pi / 6,
            gripper_status_raw=63,
        )
    )
    assert len(r["gripper"]["faults"]) == 6
    assert r["gripper"]["unit"] == "rad"
    assert "30.000 deg" in report.summary(r)


@pytest.mark.parametrize(
    "updates",
    [
        {"protocol_declared": "auto"},
        {"arm_status_hex": "01"},
        {"arm_status_hex": "xx" * 8},
        {"joint_rad": [0] * 5},
        {"joint_rad": [float("nan")] * 6},
        {"gripper_status_raw": 256},
        {"gripper_effort_raw": 32768},
        {"protocol_declared": "v2", "gripper_mode": "angle"},
        {"gripper_width_m": float("inf")},
        {"gripper_angle_rad": 0},
    ],
)
def test_invalid_snapshot(updates):
    with pytest.raises(ValueError):
        report.decode(data(**updates))


def test_cli_requires_explicit_settings_and_delegates(capsys):
    with patch.object(report, "receive", return_value=data()) as recv:
        with pytest.raises(SystemExit):
            report.main(["--channel", "0", "--protocol", "v3"])
        recv.assert_not_called()
        assert (
            report.main(
                [
                    "--channel",
                    "2",
                    "--protocol",
                    "v3",
                    "--init-adapter",
                    "--timeout",
                    "1",
                ]
            )
            == 0
        )
        recv.assert_called_once_with(2, "v3", 1.0, True)
        assert "运动控制保持禁用" in capsys.readouterr().out


def test_timeout_closes_receive_bus_and_reports_error(capsys):
    bus = Mock()
    bus.recv.return_value = None
    backend = Mock()
    backend.Bus.return_value = bus
    ticks = iter([0.0, 0.1, 0.2])

    def timed_receive(*args):
        return receive(
            *args, backend=backend, wall=lambda: 100.0, monotonic=lambda: next(ticks)
        )

    with patch.object(report, "receive", side_effect=timed_receive):
        assert (
            report.main(
                [
                    "--channel",
                    "0",
                    "--protocol",
                    "v2",
                    "--init-adapter",
                    "--timeout",
                    "0.05",
                ]
            )
            == 1
        )
    bus.shutdown.assert_called_once()
    bus.send.assert_not_called()
    assert "接收反馈失败" in capsys.readouterr().err
