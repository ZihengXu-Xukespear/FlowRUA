"""Check plan admission and sequence expansion independently of the online model."""

from types import SimpleNamespace

import pytest

from policy import safe_plan


def world(k):
    return SimpleNamespace(
        key=k, objects=["red", "white"] if k in ("03", "04") else ["red"]
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("01", "STACK"),
        ("03", "SWAP"),
        ("04", "PRESS"),
        ("01", "GREEN PRESS"),
        ("02", '__import__("os")'),
        ("01", ""),
        ("03", "BLUE YELLOW"),
        ("05", "GREEN"),
    ],
)
def test_bad(key, value):
    with pytest.raises(ValueError):
        safe_plan(value, world(key))


def test_plans():
    assert safe_plan("SWAP", world("04")) == [
        ("red", "GREEN"),
        ("white", "YELLOW"),
        ("red", "BLUE"),
    ]
    assert safe_plan("YELLOW PRESS", world("05")) == [
        ("red", "YELLOW"),
        ("button", "PRESS"),
    ]
