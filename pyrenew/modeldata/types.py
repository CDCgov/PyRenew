"""Dated observations and ordered population descriptions."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TypedDict

import jax
import numpy as np
import polars as pl
from numpy.typing import NDArray

from pyrenew.time import convert_date

type DateInput = date | datetime | np.datetime64 | str
type CollectionInput[T] = Sequence[T] | NDArray[np.generic] | jax.Array | pl.Series
type NumericValue = int | float | None


class CountArguments(TypedDict, total=False):
    """Execution arrays and reporting metadata for a count process."""

    obs: jax.Array | None
    period_end_times: jax.Array
    subpop_indices: jax.Array
    right_truncation_offset: int | None


class MeasurementArguments(TypedDict):
    """Sparse execution arrays with a fixed number of sensor parameters."""

    obs: jax.Array | None
    times: jax.Array
    subpop_indices: jax.Array
    sensor_indices: jax.Array
    n_sensors: int


def _collection(values: object) -> tuple[object, ...]:
    """Copy a supported one-dimensional collection without coercing its values.

    Returns
    -------
    tuple[object, ...]
        Copied entries in input order.
    """
    if isinstance(values, (np.ndarray, jax.Array, pl.Series)):
        if isinstance(values, (np.ndarray, jax.Array)) and values.ndim != 1:
            raise ValueError("expected a one-dimensional collection")
        return tuple(
            values.to_list() if isinstance(values, pl.Series) else np.asarray(values)
        )
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return tuple(values)
    raise TypeError("expected a sequence, array, or Polars Series")


def _date(value: object) -> date:
    """Convert a supported date to datetime.date, retaining its calendar date.

    Returns
    -------
    date
        Calendar date with the time component discarded.
    """
    if value is None or (isinstance(value, np.datetime64) and np.isnat(value)):
        raise ValueError("date must not be missing")
    if isinstance(value, str):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(f"expected YYYY-MM-DD, got {value!r}")
        try:
            value = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"invalid date {value!r}") from error
    if not isinstance(value, (date, datetime, np.datetime64)):
        raise TypeError(f"unsupported date {value!r}")
    try:
        return convert_date(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"invalid date {value!r}") from error


def _value(value: object) -> NumericValue:
    """Preserve integers and finite real values, representing missing values as None.

    Returns
    -------
    NumericValue
        Supplied numeric value, or None for a missing value.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("expected an integer, float, or missing value")
    if isinstance(value, (int, np.integer)):
        return int(value)
    result = float(value)
    if math.isnan(result):
        return None
    if not math.isfinite(result):
        raise ValueError("value must be finite or missing")
    return result


def _label(value: object, *, optional: bool = True) -> str | None:
    """Validate a string label without changing its spelling.

    Returns
    -------
    str | None
        Validated label with its spelling preserved, or None.
    """
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise TypeError("expected a string label")
    if not value.strip():
        raise ValueError("label must not be empty")
    return value


def _convert_rows[T](
    values: object, convert: Callable[[object], T], field: str, *, label: bool = False
) -> tuple[T, ...]:
    """Convert an input collection, identifying invalid fields and rows in errors.

    Returns
    -------
    tuple[T, ...]
        Converted entries in input order.
    """
    try:
        entries = _collection(values)
    except (TypeError, ValueError) as error:
        raise type(error)(f"{field}: {error}") from error
    result: list[T] = []
    for i, value in enumerate(entries):
        try:
            result.append(convert(value))
        except (TypeError, ValueError) as error:
            context = f"row {i}, {field}" if label else f"row {i}"
            raise type(error)(f"{context}: {error}") from error
    return tuple(result)


@dataclass(frozen=True, init=False)
class SubpopulationData:
    """Describe an ordered population partition and optional whole-population name.

    Parameters
    ----------
    subpopulations
        Nonempty sequence of unique names and finite nonnegative fractions
        summing to one. Ordering and zero fractions are preserved.
    name
        Whole-population label. Defaults to the sole entry's name for a single
        entry, otherwise None. For multiple entries it must be distinct from them.
    """

    subpopulations: tuple[tuple[str, float], ...]
    name: str | None

    def __init__(
        self, subpopulations: Sequence[tuple[str, float]], *, name: str | None = None
    ) -> None:
        """Validate and copy an ordered population partition."""
        pairs: list[tuple[str, float]] = []
        try:
            supplied = _collection(subpopulations)
        except (TypeError, ValueError) as error:
            raise type(error)(f"subpopulations: {error}") from error
        for i, pair in enumerate(supplied):
            try:
                entries = _collection(pair)
            except (TypeError, ValueError) as error:
                raise type(error)(f"subpopulations entry {i}: {error}") from error
            if len(entries) != 2:
                raise ValueError("Each subpopulation must have a name and fraction")
            try:
                label = _label(entries[0], optional=False)
                fraction = _value(entries[1])
            except (TypeError, ValueError) as error:
                raise type(error)(f"subpopulations entry {i}: {error}") from error
            assert label is not None
            if fraction is None or fraction < 0:
                raise ValueError("Population fractions must be finite and nonnegative")
            pairs.append((label, float(fraction)))
        names = tuple(label for label, _ in pairs)
        if not pairs or len(set(names)) != len(names):
            raise ValueError("Supply at least one subpopulation with unique names")
        if not np.isclose(sum(fraction for _, fraction in pairs), 1.0, atol=1e-6):
            raise ValueError("Population fractions must sum to one")
        try:
            _label(name)
        except (TypeError, ValueError) as error:
            raise type(error)(f"population name: {error}") from error
        if len(pairs) > 1 and name in names:
            raise ValueError(
                "Whole-population name must differ from subpopulation names"
            )
        object.__setattr__(self, "subpopulations", tuple(pairs))
        object.__setattr__(
            self, "name", names[0] if name is None and len(pairs) == 1 else name
        )

    @property
    def names(self) -> tuple[str, ...]:
        """Return subpopulation names in model order.

        Returns
        -------
        tuple[str, ...]
            Subpopulation names in model order.
        """
        return tuple(name for name, _ in self.subpopulations)

    @property
    def fractions(self) -> tuple[float, ...]:
        """Return fractions in model order, including zero fractions.

        Returns
        -------
        tuple[float, ...]
            Supplied fractions in model order.
        """
        return tuple(fraction for _, fraction in self.subpopulations)

    def index(self, name: str) -> int:
        """Return a subpopulation's model index; raise ValueError if unknown.

        Returns
        -------
        int
            Zero-based position of the requested subpopulation.
        """
        return self.names.index(name)


@dataclass(init=False)
class ObservationData:
    """Hold dated values and optional population and sensor labels for one process.

    Parameters
    ----------
    dates
        One-dimensional dates, datetimes, NumPy dates, or YYYY-MM-DD strings.
        Timestamps retain their calendar date without timezone conversion.
        All dated rows, including rows with missing values, determine the training
        window in prepare_model_data(). Weekly count dates label period ends.
    values
        One-dimensional integers, floats, or missing values (None or NaN).
        Zero is observed; booleans, complex values, and infinities are rejected.
    subpopulations
        Optional string labels, one per row. Null labels are permitted.
    sensors
        Optional string labels, one per row. Measurements require sensor labels
        during preparation, including on rows with missing values.
    reporting_cutoff_date
        Last reporting date represented by the input. May be assigned after
        reading; preparation revalidates it. Required for reporting-adjusted counts.

    Notes
    -----
    Collections are copied to tuples and must have matching lengths. An empty
    ObservationData is valid, but prepare_model_data() requires at least one
    dated row across all processes to infer training bounds. Each measurement
    process also requires rows establishing its sensors. Process-specific value
    and label checks occur during preparation.
    """

    dates: tuple[date, ...]
    values: tuple[NumericValue, ...]
    subpopulations: tuple[str | None, ...]
    sensors: tuple[str | None, ...]
    reporting_cutoff_date: DateInput | None

    def __init__(
        self,
        dates: CollectionInput[DateInput],
        values: CollectionInput[NumericValue],
        *,
        subpopulations: CollectionInput[str | None] | None = None,
        sensors: CollectionInput[str | None] | None = None,
        reporting_cutoff_date: DateInput | None = None,
    ) -> None:
        """Copy rows, convert dates, and represent missing values as None."""
        self.dates = _convert_rows(dates, _date, "dates")
        self.values = _convert_rows(values, _value, "values")
        for field, labels in (("subpopulations", subpopulations), ("sensors", sensors)):
            copied = (
                (None,) * len(self.dates)
                if labels is None
                else _convert_rows(labels, _label, field, label=True)
            )
            setattr(self, field, copied)
        if (
            len(
                {
                    len(self.dates),
                    len(self.values),
                    len(self.subpopulations),
                    len(self.sensors),
                }
            )
            != 1
        ):
            raise ValueError(
                "Dates, values, subpopulations, and sensors must have matching lengths"
            )
        try:
            self.reporting_cutoff_date = (
                None if reporting_cutoff_date is None else _date(reporting_cutoff_date)
            )
        except (TypeError, ValueError) as error:
            raise type(error)(f"reporting_cutoff_date: {error}") from error
