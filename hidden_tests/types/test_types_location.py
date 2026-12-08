"""archivist.types.Location: at-most-one rule and value checks (D38, D48, D78, D82; P-61)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from archivist.types import Location

from types_helpers import expect_eq, expect_ok, expect_raises

VE = (ValidationError,)


def test_empty_location_is_valid_and_all_none():
    loc = expect_ok(lambda: Location(), "Location()")
    expect_eq("Location() -> (heading, page, timestamp)", (None, None, None),
              (loc.heading, loc.page, loc.timestamp))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heading": "Tavern"},
        {"heading": "The Tavern › Upstairs"},
        {"heading": "Ünïcödé Überschrift"},
        {"page": 1},
        {"page": 2},
        {"page": 9999},
        {"timestamp": "00:00:00"},
        {"timestamp": "01:02:03"},
        {"timestamp": "23:59:59"},
        {"timestamp": "00:59:59"},
        {"timestamp": "99:59:59"},  # contract limits only minutes/seconds
    ],
)
def test_single_field_set_is_valid(kwargs):
    loc = expect_ok(lambda: Location(**kwargs), f"Location(**{kwargs!r})")
    expected = {"heading": None, "page": None, "timestamp": None, **kwargs}
    actual = {"heading": loc.heading, "page": loc.page, "timestamp": loc.timestamp}
    expect_eq(f"Location(**{kwargs!r})", expected, actual)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heading": None, "page": 3},
        {"heading": "Tavern", "page": None, "timestamp": None},
        {"heading": None, "page": None, "timestamp": "00:01:02"},
    ],
)
def test_explicit_none_does_not_count_as_set(kwargs):
    loc = expect_ok(lambda: Location(**kwargs), f"Location(**{kwargs!r})")
    actual = {"heading": loc.heading, "page": loc.page, "timestamp": loc.timestamp}
    expected = {"heading": None, "page": None, "timestamp": None, **kwargs}
    expect_eq(f"Location(**{kwargs!r})", expected, actual)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heading": "Tavern", "page": 1},
        {"heading": "Tavern", "timestamp": "00:00:01"},
        {"page": 1, "timestamp": "00:00:01"},
        {"heading": "Tavern", "page": 1, "timestamp": "00:00:01"},
    ],
)
def test_more_than_one_field_set_is_rejected(kwargs):
    expect_raises(lambda: Location(**kwargs), f"Location(**{kwargs!r})", VE)


@pytest.mark.parametrize("page", [0, -1, -100])
def test_page_must_be_at_least_one(page):
    expect_raises(lambda: Location(page=page), f"Location(page={page!r})", VE)


@pytest.mark.parametrize(
    "timestamp",
    [
        "00:60:00",   # minutes >= 60
        "00:00:60",   # seconds >= 60
        "00:99:99",
        "0:00:00",    # one-digit hours
        "00:0:00",
        "00:00:0",
        "000:00:00",  # three-digit hours
        "00:00",
        "00:00:00:00",
        "00:00:00.000",
        "aa:bb:cc",
        "00-00-00",
        "00.00.00",
        " 00:00:00",
        "00:00:00 ",
        "[00:00:00]",
        "",
        "-1:00:00",
    ],
)
def test_bad_timestamp_is_rejected(timestamp):
    expect_raises(lambda: Location(timestamp=timestamp), f"Location(timestamp={timestamp!r})", VE)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page": "3"},
        {"page": 1.0},
        {"page": 2.5},
        {"heading": 5},
        {"heading": b"Tavern"},
        {"timestamp": 30},
        {"timestamp": b"00:00:01"},
    ],
)
def test_wrong_typed_location_field_is_rejected(kwargs):
    expect_raises(lambda: Location(**kwargs), f"Location(**{kwargs!r})", VE)


@pytest.mark.parametrize("kwargs", [{"line": 3}, {"heading": "A", "anchor": "x"}, {"Heading": "A"}])
def test_extra_location_field_is_rejected(kwargs):
    expect_raises(lambda: Location(**kwargs), f"Location(**{kwargs!r})", VE)
