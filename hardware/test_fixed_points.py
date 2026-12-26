from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from fixed_points import map_observation, record


def test_pair_calibration():
    pairs = [
        {"camera_mm": [x, y, 600], "base_mm": [x + 200, y - 35, 30]}
        for x in range(-50, 51, 50)
        for y in range(-50, 51, 50)
    ]
    pairs[1], pairs[6] = pairs[6], pairs[1]
    data = {"serial": "123456", "pairs": pairs}
    with TemporaryDirectory() as d:
        with pytest.raises(ValueError):
            record(data, "123457", Path(d))
        summary, solution = record(data, "123456", Path(d))
        assert summary["check_max_mm"] < 0.001
        target = {"xyz_mm": [10, -20, 600]}
        assert map_observation(target, solution, "123456")["base_surface_mm"] == [
            210,
            -55,
            30,
        ]
        assert map_observation(target, solution, "999999") == target
        pairs[8]["base_mm"] = [0, 0, 0]
        with pytest.raises(ValueError):
            record(data, "123456", Path(d))
        assert len(list(Path(d).glob("*.json"))) == 1
