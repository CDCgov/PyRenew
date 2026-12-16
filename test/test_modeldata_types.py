"""Date conversion, missing values, and ordered population descriptions."""

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from pyrenew.modeldata import ObservationData, SubpopulationData


@pytest.mark.parametrize("container", [list, tuple, np.array, jnp.array, pl.Series])
def test_numeric_containers(container: type) -> None:
    """Supported containers retain zero and represent NaN as None."""
    result = ObservationData(["2026-01-01"] * 3, container([0.0, np.nan, 2.0]))
    assert result.values == (0, None, 2)
    assert result.subpopulations == result.sensors == (None,) * 3


def test_dates_precision_and_copy() -> None:
    """Convert dates without timezone conversion and preserve large integers."""
    dates = [
        "2026-01-01",
        datetime(2026, 1, 2, 23, tzinfo=UTC),
        np.datetime64("2026-01-03T12:00"),
    ]
    values = [2**53 + 1, 0, None]
    result = ObservationData(dates, values)
    dates.clear()
    values[0] = 3
    assert result.values == (2**53 + 1, 0, None)
    assert result.dates == tuple(date(2026, 1, day) for day in [1, 2, 3])
    updated = replace(result, reporting_cutoff_date="2026-01-05")
    assert updated.reporting_cutoff_date == date(2026, 1, 5)
    assert result.reporting_cutoff_date is None
    with pytest.raises(FrozenInstanceError):
        result.values = (3,)
    assert ObservationData([], []).dates == ()


@pytest.mark.parametrize("value", [True, 1j, "3", float("inf"), -float("inf")])
def test_bad_values(value: object) -> None:
    """Reject unsupported numeric representations with row context."""
    with pytest.raises((ValueError, TypeError), match="row 0"):
        ObservationData(["2026-01-01"], [value])


@pytest.mark.parametrize(
    "value",
    [None, np.datetime64("NaT", "D"), "2026-02-30", "20260101", "2026-01-01T00:00", 1],
)
def test_bad_dates(value: object) -> None:
    """Reject missing and invalid dates."""
    with pytest.raises((ValueError, TypeError), match="row 0"):
        ObservationData([value], [1])


def test_lengths_dimensions_and_labels() -> None:
    """Reject mismatched lengths, nested arrays, and invalid labels."""
    with pytest.raises(ValueError, match="matching lengths"):
        ObservationData([], [1])
    with pytest.raises(ValueError, match="one-dimensional"):
        ObservationData([], np.ones((2, 2)))
    for labels in [[1], [""]]:
        with pytest.raises((TypeError, ValueError)):
            ObservationData(["2026-01-01"], [1], sensors=labels)


def test_population_order_names_and_copy() -> None:
    """Preserve partition order, zero fractions, and the single-entry naming rule."""
    pairs = [("B", 0.6), ("A", 0.4), ("C", 0.0)]
    result = SubpopulationData(pairs, name="State")
    pairs.clear()
    assert result.names == ("B", "A", "C")
    assert result.fractions == (0.6, 0.4, 0.0)
    assert result.index("A") == 1
    with pytest.raises(ValueError):
        result.index("Unknown")
    assert SubpopulationData([("A", 1.0)]).name == "A"
    assert SubpopulationData([("A", 1.0)], name="A").name == "A"
    assert SubpopulationData([("A", 0.5), ("B", 0.5)]).name is None


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [("A", 0.2)],
        [("A", 1.0), ("A", 0.0)],
        [("A", -1.0), ("B", 2.0)],
        [("", 1.0)],
        [("A", float("nan"))],
    ],
)
def test_bad_partitions(pairs: list) -> None:
    """Reject invalid partitions without changing fractions."""
    with pytest.raises((ValueError, TypeError)):
        SubpopulationData(pairs)


def test_whole_population_name_collision() -> None:
    """A whole-population label must not duplicate a multi-entry constituent."""
    with pytest.raises(ValueError):
        SubpopulationData([("A", 0.5), ("B", 0.5)], name="A")


def test_datetime_collection_and_local_date() -> None:
    """Accept date arrays and retain a timestamp's local date across UTC boundaries."""
    from datetime import timedelta, timezone

    timestamp = datetime(2026, 1, 1, 23, tzinfo=timezone(-timedelta(hours=8)))
    for dates in [
        [timestamp],
        pl.Series([timestamp], dtype=pl.Datetime(time_zone="Etc/GMT+8")),
        np.array(["2026-01-01T23:00"], dtype="datetime64[m]"),
    ]:
        assert ObservationData(dates, [1]).dates == (date(2026, 1, 1),)


@pytest.mark.parametrize("values", [1, "1", {1}])
def test_unsupported_value_collections(values: object) -> None:
    """Reject scalar, string, and unordered inputs with field context."""
    with pytest.raises(TypeError, match="values: expected a sequence"):
        ObservationData(["2026-01-01"], values)


@pytest.mark.parametrize(
    "value", [np.datetime64("0000-01-01"), np.datetime64("10000-01-01")]
)
def test_dates_outside_python_range(value: np.datetime64) -> None:
    """Report out-of-range NumPy dates as invalid dates with row context."""
    with pytest.raises(ValueError, match="row 0: invalid date"):
        ObservationData([value], [1])


@pytest.mark.parametrize(
    "pairs,error,message",
    [
        (None, TypeError, "subpopulations: expected a sequence"),
        (np.ones((1, 2)), ValueError, "subpopulations: expected a one-dimensional"),
        ([1], TypeError, "subpopulations entry 0: expected a sequence"),
        (
            [np.ones((1, 2))],
            ValueError,
            "subpopulations entry 0: expected a one-dimensional",
        ),
        ([("A",)], ValueError, "Each subpopulation must have a name and fraction"),
        (
            [("A", 1.0, "extra")],
            ValueError,
            "Each subpopulation must have a name and fraction",
        ),
    ],
)
def test_malformed_partitions(
    pairs: object, error: type[Exception], message: str
) -> None:
    """Reject malformed partition containers and entries with useful context."""
    with pytest.raises(error, match=message):
        SubpopulationData(pairs)


@pytest.mark.parametrize(
    "name,error,message",
    [(1, TypeError, "string label"), (" ", ValueError, "must not be empty")],
)
def test_invalid_population_names(
    name: object, error: type[Exception], message: str
) -> None:
    """Identify invalid whole-population names separately from partition entries."""
    with pytest.raises(error, match=f"population name: .*{message}"):
        SubpopulationData([("A", 1.0)], name=name)


@pytest.mark.parametrize(
    "changes,error,message",
    [
        (
            {"reporting_cutoff_date": 123},
            TypeError,
            "reporting_cutoff_date: unsupported date",
        ),
        (
            {"reporting_cutoff_date": "2026-02-30"},
            ValueError,
            "reporting_cutoff_date: invalid date",
        ),
    ],
)
def test_replacements_are_validated(
    changes: dict[str, object], error: type[Exception], message: str
) -> None:
    """Replacing data applies the same validation as initial construction."""
    data = ObservationData(["2026-01-04"], [1])
    with pytest.raises(error, match=message):
        replace(data, **changes)
