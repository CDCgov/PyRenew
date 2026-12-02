"""Prepare fitting arrays and inspect how dated rows enter a model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import polars as pl

from pyrenew.latent import PopulationInfections
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata.types import (
    CountArguments,
    DateInput,
    MeasurementArguments,
    NumericValue,
    ObservationData,
    SubpopulationData,
    _date,
)
from pyrenew.observation.count_observations import CountObservation
from pyrenew.observation.measurement_observations import MeasurementObservation

if TYPE_CHECKING:
    from pyrenew.modeldata.predict import PredictionData

_LABEL_SCHEMA = {
    "observation": pl.String,
    "population": pl.String,
    "subpopulation": pl.String,
    "sensor": pl.String,
}
_PERIOD_SCHEMA = {"period_start": pl.Date, "period_end": pl.Date}
ALIGNED_SCHEMA = {
    **_LABEL_SCHEMA,
    **_PERIOD_SCHEMA,
    "value": pl.Float64,
    "source_row": pl.Int64,
    "time_index": pl.Int64,
    "period_index": pl.Int64,
    "subpopulation_index": pl.Int64,
    "sensor_index": pl.Int64,
    "used_in_likelihood": pl.Boolean,
}


@dataclass(frozen=True)
class _Row:
    """Retain a supplied date, value, labels, and resolved model positions."""

    start: date
    end: date
    value: NumericValue
    population: int | None
    sensor: str | None
    source: int | None


@dataclass(frozen=True)
class _Process:
    """Keep the prepared settings and supplied rows of one observation process."""

    name: str
    process: CountObservation | MeasurementObservation
    rows: tuple[_Row, ...]
    offset: int
    n_populations: int
    reporting_offset: int | None
    sensor_labels: tuple[str, ...] = ()


def _daily_dates(start: date, end: date) -> tuple[date, ...]:
    """List the inclusive daily axis.

    Returns
    -------
    tuple[date, ...]
        Every date from start through end, inclusive.
    """
    return tuple(start + timedelta(days=i) for i in range((end - start).days + 1))


def _execution_value(value: NumericValue, *, count: bool) -> None:
    """Check values before conversion to the active JAX floating-point dtype."""
    if value is None:
        return
    if count and (value < 0 or (isinstance(value, float) and not value.is_integer())):
        raise ValueError("counts must be nonnegative integers")
    try:
        with np.errstate(over="ignore"):
            converted = np.asarray(value, dtype=jnp.asarray(0.0).dtype).item()
    except (OverflowError, ValueError) as error:
        raise ValueError(
            "value cannot be represented in the execution dtype"
        ) from error
    if not np.isfinite(converted):
        raise ValueError("value must remain finite in the execution dtype")
    if count and int(converted) != int(value):
        raise ValueError("count cannot be represented exactly in the execution dtype")


def _population_index(
    label: str | None,
    aggregate: bool,
    populations: SubpopulationData | None,
) -> int | None:
    """Resolve row population labels according to the observation's coverage.

    Returns
    -------
    int | None
        Selected model position, or None for whole-population counts.
    """
    if aggregate or populations is None:
        if label is not None:
            raise ValueError("subpopulation label must be null")
        return None if aggregate else 0
    if label is None and len(populations.names) == 1:
        return 0
    if label is None or label not in populations.names:
        raise ValueError(f"unknown or missing subpopulation {label!r}")
    return populations.index(label)


def _row_order(row: _Row) -> tuple[date, int, str]:
    """Order rows by date, population position, then sensor label.

    Returns
    -------
    tuple[date, int, str]
        Date, population position, and sensor label used for sorting.
    """
    return row.end, -1 if row.population is None else row.population, row.sensor or ""


def _period_index(time: int, offset: int, period_days: int) -> int:
    """Convert a daily period-end index to its count-array position.

    Returns
    -------
    int
        Zero-based position on the count reporting grid.
    """
    return (time - offset - period_days + 1) // period_days


def _count_arguments(
    record: _Process,
    n_total: int,
    axis_start: date,
    rows: tuple[_Row, ...],
    *,
    prediction: bool = False,
) -> CountArguments:
    """Construct dense or sparse count arguments on the shared daily axis.

    Returns
    -------
    CountArguments
        Count values, indices, and applicable reporting offset.
    """
    process = record.process
    assert isinstance(process, CountObservation)
    aggregate = process.infection_resolution() == "aggregate"
    args: CountArguments = {}
    if process.reporting_schedule == "regular":
        if prediction:
            args["obs"] = None
        else:
            n_periods = process.count_calendar(n_total, axis_start.weekday())[1]
            shape = (n_periods,) if aggregate else (n_periods, record.n_populations)
            values = np.full(shape, np.nan, dtype=jnp.asarray(0.0).dtype)
            for row in rows:
                index = _period_index(
                    (row.end - axis_start).days,
                    record.offset,
                    process.aggregation_period,
                )
                if row.value is not None:
                    values[index if aggregate else (index, row.population)] = row.value
            args["obs"] = jnp.asarray(values)
        if not aggregate:
            args["subpop_indices"] = jnp.arange(record.n_populations)
    else:
        selected = (
            rows if prediction else tuple(row for row in rows if row.value is not None)
        )
        args["obs"] = (
            None
            if prediction
            else jnp.asarray([row.value for row in selected], dtype=float)
        )
        args["period_end_times"] = jnp.asarray(
            [(row.end - axis_start).days for row in selected], dtype=int
        )
        if not aggregate:
            args["subpop_indices"] = jnp.asarray(
                [row.population for row in selected], dtype=int
            )
    if process.right_truncation_rv is not None:
        args["right_truncation_offset"] = (
            None if prediction else record.reporting_offset
        )
    return args


def _measurement_arguments(
    record: _Process,
    axis_start: date,
    rows: tuple[_Row, ...],
    *,
    prediction: bool = False,
) -> MeasurementArguments:
    """Select measurement rows with fixed population and sensor indices.

    Returns
    -------
    MeasurementArguments
        Measurement values and indices with a fixed sensor count.
    """
    selected = (
        rows if prediction else tuple(row for row in rows if row.value is not None)
    )
    return {
        "obs": None
        if prediction
        else jnp.asarray([row.value for row in selected], dtype=float),
        "times": jnp.asarray(
            [(row.end - axis_start).days for row in selected], dtype=int
        ),
        "subpop_indices": jnp.asarray([row.population for row in selected], dtype=int),
        "sensor_indices": jnp.asarray(
            [record.sensor_labels.index(row.sensor) for row in selected], dtype=int
        ),
        "n_sensors": len(record.sensor_labels),
    }


def _inspection_row(
    row: _Row, record: _Process, populations: SubpopulationData | None, axis_start: date
) -> dict[str, object]:
    """Describe a row's labels, positions, and contribution to the likelihood.

    Returns
    -------
    dict[str, object]
        Labels, array positions, value, and likelihood flag.
    """
    time = (row.end - axis_start).days
    return {
        "observation": record.name,
        "population": None if populations is None else populations.name,
        "subpopulation": None
        if populations is None or row.population is None
        else populations.subpopulations[row.population][0],
        "sensor": row.sensor,
        "period_start": row.start,
        "period_end": row.end,
        "value": None if row.value is None else float(row.value),
        "source_row": row.source,
        "time_index": time,
        "period_index": _period_index(
            time, record.offset, record.process.aggregation_period
        )
        if isinstance(record.process, CountObservation)
        else None,
        "subpopulation_index": row.population,
        "sensor_index": record.sensor_labels.index(row.sensor)
        if row.sensor in record.sensor_labels
        else None,
        "used_in_likelihood": row.source is not None and row.value is not None,
    }


def _observation_rows(
    name: str,
    process: CountObservation | MeasurementObservation,
    data: ObservationData,
    populations: SubpopulationData | None,
) -> tuple[_Row, ...]:
    """Validate observation keys and values and resolve their reporting periods.

    Returns
    -------
    tuple[_Row, ...]
        All supplied rows ordered by date, population, and sensor.
    """
    is_count = isinstance(process, CountObservation)
    period_days = (
        process.aggregation_period if isinstance(process, CountObservation) else 1
    )
    rows: list[_Row] = []
    seen: dict[tuple[date, int | None, str | None], int] = {}
    for i, (day, value, label, sensor) in enumerate(
        zip(data.dates, data.values, data.subpopulations, data.sensors, strict=True)
    ):
        try:
            _execution_value(value, count=is_count)
            population = _population_index(
                label,
                process.infection_resolution() == "aggregate",
                populations,
            )
        except (TypeError, ValueError) as error:
            raise type(error)(f"Observation {name!r}, row {i}: {error}") from error
        if is_count and sensor is not None:
            raise ValueError(
                f"Observation {name!r}, row {i}: counts require null sensor labels"
            )
        if not is_count and sensor is None:
            raise ValueError(
                f"Observation {name!r}, row {i}: measurements require sensor labels"
            )
        if isinstance(process, CountObservation) and process.aggregation == "weekly":
            assert process.start_dow is not None
            if day.weekday() != (process.start_dow + 6) % 7:
                raise ValueError(
                    f"Observation {name!r}, row {i}: {day} is not a configured week-ending date"
                )
        row = _Row(
            day - timedelta(days=period_days - 1),
            day,
            value,
            population,
            sensor,
            i,
        )
        key = (day, population, sensor)
        if key in seen:
            raise ValueError(
                f"Observation {name!r}, row {i}: duplicate key {key}; first supplied at row {seen[key]}"
            )
        seen[key] = i
        rows.append(row)
    return tuple(sorted(rows, key=_row_order))


@dataclass
class ModelData:
    """Prepared fitting arguments, dates, population labels, and aligned observations.

    Obtain this object with prepare_model_data(). Unpack model_kwargs into
    model.run(), supplying population_size and sampler settings separately.
    training_start and training_end cover all supplied observation periods,
    including rows with missing values. daily_dates also includes the model's
    preceding initialization history. aligned_observations shows model positions
    and likelihood flags; regular count grids include initialization and absent
    cells. Changes to public dictionaries or tables do not alter the stored
    preparation records.
    """

    model_kwargs: dict[str, object]
    training_start: date
    training_end: date
    daily_dates: tuple[date, ...]
    subpopulations: SubpopulationData | None
    sensor_labels: dict[str, tuple[str, ...]]
    aligned_observations: pl.DataFrame
    _processes: tuple[_Process, ...] = field(repr=False)
    _n_init: int = field(repr=False)
    _populations: SubpopulationData | None = field(repr=False)

    def for_prediction(self, *, end_date: DateInput) -> PredictionData:
        """Prepare fitted-period predictions and forecasts through an inclusive date.

        Parameters
        ----------
        end_date
            Final prediction date, on or after training_end. Counts follow their
            configured calendar. Fitted-period targets are supplied rows,
            including missing-valued rows. Forecasts extend beyond the inferred
            training_end. Reporting adjustment is disabled.

        Returns
        -------
        PredictionData
            Independent execution arguments, return sites, and labeled targets.
        """
        from pyrenew.modeldata.predict import _prepare_prediction

        return _prepare_prediction(self, end_date)


def prepare_model_data(
    model: MultiSignalModel,
    observations: Mapping[str, ObservationData],
    *,
    subpopulations: SubpopulationData | None = None,
) -> ModelData:
    """Prepare dated observations for fitting a builder-created MultiSignalModel.

    Parameters
    ----------
    model
        Model created by PyrenewBuilder. Its initialization history, observation
        calendars, and population coverage determine array positions.
    observations
        ObservationData objects keyed by configured process name. All supplied
        rows determine the training window, including rows with missing values.
        Remove undesired rows before calling this function. Missing count
        processes are unobserved; measurements require rows establishing sensors.
        Invalid rows and duplicates raise errors. Missing values contribute no
        likelihood.
    subpopulations
        Ordered population partition. Required for subpopulation latent models;
        optional with one entry for PopulationInfections.

    Returns
    -------
    ModelData
        Arguments for model.run(), inferred training bounds, and aligned
        observations. Population size and sampler settings remain caller arguments.

    Raises
    ------
    ValueError
        If no dated rows are supplied across all processes, or observation data
        fails validation. Dated rows with entirely missing values are allowed.

    Notes
    -----
    The inclusive training window runs from the earliest supplied period start
    to the latest supplied period end across all processes. Daily counts and
    measurements use their observation date for both bounds. Weekly counts use
    the configured week-ending date and begin six days earlier. Initialization
    history is added before training_start using the model's initialization length.
    Keep dated rows with missing values to preserve coverage when masking data.
    Use ModelData.for_prediction() to extend predictions beyond training_end.
    """
    if not isinstance(model, MultiSignalModel) or not isinstance(observations, Mapping):
        raise TypeError("Expected a MultiSignalModel and observation mapping")
    if subpopulations is not None and not isinstance(subpopulations, SubpopulationData):
        raise TypeError("subpopulations must be SubpopulationData")
    if not isinstance(model.latent, PopulationInfections) and subpopulations is None:
        raise ValueError("Subpopulation latent models require SubpopulationData")
    if (
        isinstance(model.latent, PopulationInfections)
        and subpopulations is not None
        and len(subpopulations.names) != 1
    ):
        raise ValueError("PopulationInfections requires one subpopulation")
    unknown = set(observations) - set(model.observations)
    if unknown:
        raise ValueError(f"Unknown observation names: {sorted(unknown)}")
    supplied_data: dict[str, ObservationData] = {}
    supplied_rows: dict[str, tuple[_Row, ...]] = {}
    for name, process in model.observations.items():
        if not isinstance(process, (CountObservation, MeasurementObservation)):
            raise NotImplementedError(
                f"Observation {name!r}: unsupported observation process"
            )
        supplied = (
            observations[name] if name in observations else ObservationData([], [])
        )
        if not isinstance(supplied, ObservationData):
            raise TypeError(f"Observation {name!r}: expected ObservationData")
        try:
            data = ObservationData(
                supplied.dates,
                supplied.values,
                subpopulations=supplied.subpopulations,
                sensors=supplied.sensors,
                reporting_cutoff_date=supplied.reporting_cutoff_date,
            )
        except (TypeError, ValueError) as error:
            raise type(error)(f"Observation {name!r}: {error}") from error
        supplied_data[name] = data
        supplied_rows[name] = _observation_rows(name, process, data, subpopulations)
    all_rows = [row for rows in supplied_rows.values() for row in rows]
    if not all_rows:
        raise ValueError(
            "At least one dated observation row is required to infer training bounds"
        )
    start = min(row.start for row in all_rows)
    end = max(row.end for row in all_rows)
    n_init = model.latent.n_initialization_points
    axis_start = start - timedelta(days=n_init)
    daily = _daily_dates(axis_start, end)
    n_populations = 1 if subpopulations is None else len(subpopulations.names)
    kwargs: dict[str, object] = {
        "n_days_post_init": (end - start).days + 1,
        "obs_start_date": start,
    }
    if subpopulations is not None:
        kwargs["subpop_fractions"] = jnp.asarray(subpopulations.fractions)
    records: list[_Process] = []
    aligned: list[dict[str, object]] = []
    for name, process in model.observations.items():
        assert isinstance(process, (CountObservation, MeasurementObservation))
        is_count = isinstance(process, CountObservation)
        data = supplied_data[name]
        rows = supplied_rows[name]
        cutoff = data.reporting_cutoff_date
        reporting_offset = None
        if (
            isinstance(process, CountObservation)
            and process.right_truncation_rv is not None
        ):
            if cutoff is None:
                raise ValueError(
                    f"Observation {name!r}: reporting_cutoff_date is required"
                )
            try:
                reporting_offset = (_date(cutoff) - end).days
            except (TypeError, ValueError) as error:
                raise type(error)(f"reporting_cutoff_date: {error}") from error
            if reporting_offset < 0:
                raise ValueError(
                    f"Observation {name!r}: reporting_cutoff_date must be on or after training_end"
                )
        elif cutoff is not None:
            raise ValueError(
                f"Observation {name!r}: reporting_cutoff_date requires reporting adjustment"
            )
        offset, n_periods = (
            process.count_calendar(len(daily), axis_start.weekday())
            if isinstance(process, CountObservation)
            else (0, 0)
        )
        if not is_count and not rows:
            raise ValueError(
                f"Observation {name!r}: measurements require at least one supplied row establishing sensors"
            )
        sensor_labels = tuple(
            sorted({row.sensor for row in rows if row.sensor is not None})
        )
        record = _Process(
            name,
            process,
            rows,
            offset,
            n_populations,
            reporting_offset,
            sensor_labels,
        )
        records.append(record)
        kwargs[name] = (
            _count_arguments(record, len(daily), axis_start, record.rows)
            if is_count
            else _measurement_arguments(record, axis_start, record.rows)
        )
        if (
            isinstance(process, CountObservation)
            and process.reporting_schedule == "regular"
        ):
            lookup = {(row.end, row.population): row for row in record.rows}
            populations = (
                [None]
                if process.infection_resolution() == "aggregate"
                else range(n_populations)
            )
            for period in range(n_periods):
                period_start = axis_start + timedelta(
                    days=offset + period * process.aggregation_period
                )
                period_end = period_start + timedelta(
                    days=process.aggregation_period - 1
                )
                for pop in populations:
                    row = lookup.get((period_end, pop))
                    if row is None:
                        row = _Row(period_start, period_end, None, pop, None, None)
                    aligned.append(
                        _inspection_row(row, record, subpopulations, axis_start)
                    )
        else:
            aligned.extend(
                _inspection_row(row, record, subpopulations, axis_start)
                for row in record.rows
            )
    model.validate_data(**kwargs)
    return ModelData(
        kwargs,
        start,
        end,
        daily,
        subpopulations,
        {r.name: r.sensor_labels for r in records},
        pl.DataFrame(aligned, schema=ALIGNED_SCHEMA),
        tuple(records),
        n_init,
        subpopulations,
    )
