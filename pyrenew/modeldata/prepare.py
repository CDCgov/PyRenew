"""Prepare fitting arrays and inspect how dated rows enter a model."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import polars as pl
from jax.typing import ArrayLike
from numpy.typing import NDArray

from pyrenew.convolve import compute_prop_already_reported
from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import PopulationInfections
from pyrenew.latent.temporal_processes import _TemporalOutput
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata.coordinates import (
    _latent_coordinates,
    _observation_coordinates,
    _row_grid_indices,
    _select_observation_rows,
    _SiteCoordinates,
)
from pyrenew.modeldata.types import (
    CountArguments,
    DateInput,
    MeasurementArguments,
    NumericValue,
    ObservationData,
    SubpopulationData,
    _copy_model_kwargs,
    _freeze_model_kwargs,
)
from pyrenew.observation.count_observations import CountObservation
from pyrenew.observation.measurement_observations import MeasurementObservation
from pyrenew.time import _history_start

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
    """Represents one observation's reporting period, value, and population and sensor assignments."""

    start: date
    end: date
    value: NumericValue
    population: int | None
    sensor: str | None
    source: int | None


@dataclass(frozen=True)
class _Process:
    """Groups the observations and settings needed to prepare inputs for one observation process."""

    name: str
    is_count: bool
    aggregate: bool
    period_days: int
    regular: bool
    sites: Mapping[str, str]
    rows: tuple[_Row, ...]
    offset: int
    n_populations: int
    reporting_offset: int | None
    lookback_days: int
    sensor_labels: tuple[str, ...]
    sensor_indices: Mapping[str | None, int]
    unavailable_period_ends: frozenset[date] = frozenset()

    def n_periods(self, n_total: int) -> int:
        """Count complete reporting periods on the prepared daily axis.

        Returns
        -------
        int
            Number of complete periods after the stored calendar offset.
        """
        return max(0, (n_total - self.offset) // self.period_days)


def _daily_dates(start: date, end: date) -> tuple[date, ...]:
    """List the inclusive daily axis.

    Returns
    -------
    tuple[date, ...]
        Every date from ``start`` through ``end``, inclusive.
    """
    return tuple(start + timedelta(days=i) for i in range((end - start).days + 1))


def _execution_value(
    value: NumericValue, dtype: np.dtype[np.floating], *, count: bool
) -> None:
    """Check values before conversion to the active JAX floating-point dtype."""
    if value is None:
        return
    if count and (value < 0 or (isinstance(value, float) and not value.is_integer())):
        raise ValueError("counts must be nonnegative integers")
    try:
        with np.errstate(over="ignore"):
            converted = np.asarray(value, dtype=dtype).item()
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
    indices: dict[str, int] | None,
) -> int | None:
    """Resolve row population labels according to the observation's coverage.

    Returns
    -------
    int | None
        Selected model position, or ``None`` for whole-population counts.
    """
    if aggregate or indices is None:
        if label is not None:
            raise ValueError("subpopulation label must be null")
        return None if aggregate else 0
    if label is None and len(indices) == 1:
        return 0
    if label is None or label not in indices:
        raise ValueError(f"unknown or missing subpopulation {label!r}")
    return indices[label]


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


def _unavailable_reporting_periods(
    process: CountObservation,
    axis_start: date,
    n_total: int,
    reporting_offset: int,
) -> frozenset[date]:
    """Find count periods with no reporting available before fitting.

    Fixed PMFs supplied as ``DeterministicPMF`` or ``DeterministicVariable``
    determine daily availability. Other random variables are not evaluated;
    only days after the reporting cutoff are known to be unavailable.

    Returns
    -------
    frozenset[date]
        End dates of complete periods whose daily reporting proportions are zero.
    """
    rv = process.right_truncation_rv
    pmf: ArrayLike | None
    if isinstance(rv, DeterministicPMF):
        pmf = rv.basevar.value
    elif isinstance(rv, DeterministicVariable):
        pmf = rv.value
    else:
        pmf = None
    if pmf is None:
        available = np.arange(n_total) <= n_total - 1 + reporting_offset
    else:
        available = (
            np.asarray(compute_prop_already_reported(pmf, n_total, reporting_offset))
            > 0
        )
    offset, n_periods = process.count_calendar(n_total, axis_start.weekday())
    period_days = process.aggregation_period
    period_available = (
        available[offset : offset + n_periods * period_days]
        .reshape(n_periods, period_days)
        .any(axis=1)
    )
    return frozenset(
        axis_start + timedelta(days=offset + (int(index) + 1) * period_days - 1)
        for index in np.flatnonzero(~period_available)
    )


def _used_in_likelihood(row: _Row, record: _Process) -> bool:
    """Check whether a supplied value has reporting available for its period.

    Returns
    -------
    bool
        Whether the row contributes to the prepared fitting likelihood.
    """
    return (
        row.source is not None
        and row.value is not None
        and row.end not in record.unavailable_period_ends
    )


def _execution_rows(record: _Process, rows: tuple[_Row, ...]) -> tuple[_Row, ...]:
    """Select the rows used by irregular count and measurement likelihoods.

    Returns
    -------
    tuple[_Row, ...]
        Retained rows in their prepared execution order.
    """
    return tuple(row for row in rows if _used_in_likelihood(row, record))


def _calendar_rows(
    record: _Process, axis_start: date, n_periods: int
) -> Iterator[_Row]:
    """Generate empty rows for complete count periods in population order.

    Yields
    ------
    _Row
        One row per reporting period and population, including initialization.
    """
    assert record.is_count
    populations = (None,) if record.aggregate else range(record.n_populations)
    for period in range(n_periods):
        start = axis_start + timedelta(days=record.offset + period * record.period_days)
        end = start + timedelta(days=record.period_days - 1)
        for population in populations:
            yield _Row(start, end, None, population, None, None)


def _count_arguments(
    record: _Process,
    n_total: int,
    axis_start: date,
    rows: tuple[_Row, ...],
    *,
    prediction: bool = False,
    dtype: np.dtype[np.floating] | None = None,
) -> CountArguments:
    """Construct dense or sparse count arguments on the shared daily axis.

    Returns
    -------
    CountArguments
        Count values, indices, and applicable reporting offset.
    """
    assert record.is_count
    aggregate = record.aggregate
    args: CountArguments = {}
    if record.regular:
        if prediction:
            args["obs"] = None
        else:
            n_periods = record.n_periods(n_total)
            shape = (n_periods,) if aggregate else (n_periods, record.n_populations)
            values = np.full(shape, np.nan, dtype=dtype)
            for row in rows:
                index = _period_index(
                    (row.end - axis_start).days,
                    record.offset,
                    record.period_days,
                )
                if _used_in_likelihood(row, record):
                    values[index if aggregate else (index, row.population)] = row.value
            args["obs"] = jnp.asarray(values)
        if not aggregate:
            args["subpop_indices"] = jnp.arange(record.n_populations)
    else:
        selected = rows if prediction else _execution_rows(record, rows)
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
    if record.reporting_offset is not None:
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
    selected = rows if prediction else _execution_rows(record, rows)
    return {
        "obs": None
        if prediction
        else jnp.asarray([row.value for row in selected], dtype=float),
        "times": jnp.asarray(
            [(row.end - axis_start).days for row in selected], dtype=int
        ),
        "subpop_indices": jnp.asarray([row.population for row in selected], dtype=int),
        "sensor_indices": jnp.asarray(
            [record.sensor_indices[row.sensor] for row in selected], dtype=int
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
        "period_index": _period_index(time, record.offset, record.period_days)
        if record.is_count
        else None,
        "subpopulation_index": row.population,
        "sensor_index": record.sensor_indices.get(row.sensor),
        "used_in_likelihood": _used_in_likelihood(row, record),
    }


def _observation_rows(
    name: str,
    process: CountObservation | MeasurementObservation,
    data: ObservationData,
    population_indices: dict[str, int] | None,
    dtype: np.dtype[np.floating],
) -> tuple[_Row, ...]:
    """Validate observation keys and values and resolve their reporting periods.

    Returns
    -------
    tuple[_Row, ...]
        All supplied rows ordered by date, population, and sensor.
    """
    is_count = isinstance(process, CountObservation)
    aggregate = process.infection_resolution() == "aggregate"
    period_days = (
        process.aggregation_period if isinstance(process, CountObservation) else 1
    )
    rows: list[_Row] = []
    seen: dict[tuple[date, int | None, str | None], int] = {}
    for i, (day, value, label, sensor) in enumerate(
        zip(data.dates, data.values, data.subpopulations, data.sensors, strict=True)
    ):
        try:
            _execution_value(value, dtype, count=is_count)
            population = _population_index(
                label,
                aggregate,
                population_indices,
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


@dataclass(frozen=True)
class ModelData:
    """Provides the inputs needed to fit a model to dated observations.

    Lets users inspect how observations match the model's dates and subpopulations.

    Obtain this object with ``prepare_model_data()``. Unpack ``model_kwargs`` into
    ``model.run()``, supplying sampler settings and random keys separately.
    ``population_size`` is the total population used for fitting and prediction
    and is included in ``model_kwargs``.
    See ``prepare_model_data()`` for ``training_start`` and ``training_end``.
    ``daily_dates`` also includes initialization history. ``aligned_observations``
    shows model positions and likelihood flags; regular count grids include
    initialization and absent cells. Supplied values remain visible even when
    reporting is unavailable and they are excluded from fitting.
    Preparation metadata is immutable. Argument and label dictionaries and
    inspection tables are returned as independent editable copies; immutable
    arrays are shared. Changes to the model do not alter this preparation.
    Prepare matching data and fit again after changing the model's statistical
    configuration. Use ``model.to_datatree(data)`` to examine fitted results and
    ``model.predict(data, rng_key=key, ...)`` to generate labeled predictions.
    """

    _model_kwargs: Mapping[str, object] = field(repr=False)
    population_size: float
    training_start: date
    training_end: date
    daily_dates: tuple[date, ...]
    subpopulations: SubpopulationData | None
    _aligned_observations: pl.DataFrame = field(repr=False)
    _processes: tuple[_Process, ...] = field(repr=False)
    _n_init: int = field(repr=False)
    _temporal_outputs: tuple[_TemporalOutput, ...] = field(repr=False)
    _site_coordinates: Mapping[str, _SiteCoordinates] = field(repr=False)
    _observed_site_coordinates: Mapping[str, _SiteCoordinates] = field(repr=False)
    _observed_values: Mapping[str, NDArray] = field(repr=False)

    @property
    def model_kwargs(self) -> dict[str, object]:
        """Return editable fitting arguments with shared immutable arrays.

        Returns
        -------
        dict[str, object]
            Fresh model and per-observation argument dictionaries, including
            the total population size.
        """
        return {
            **_copy_model_kwargs(self._model_kwargs),
            "population_size": self.population_size,
        }

    @property
    def sensor_labels(self) -> dict[str, tuple[str, ...]]:
        """Return sensor names in the order used by each observation process.

        Returns
        -------
        dict[str, tuple[str, ...]]
            Fresh dictionary containing immutable label tuples.
        """
        return {record.name: record.sensor_labels for record in self._processes}

    @property
    def aligned_observations(self) -> pl.DataFrame:
        """Return an editable table of observation dates and fitting positions.

        Returns
        -------
        polars.DataFrame
            Independent table sharing underlying column buffers until modified.
        """
        return self._aligned_observations.clone()

    def prepare_prediction(
        self, *, end_date: DateInput | None = None
    ) -> PredictionData:
        """Prepare prediction targets and arguments without sampling the model.

        Parameters
        ----------
        end_date
            Inclusive output endpoint, on or after ``training_end``. Defaults to
            ``training_end`` when omitted or None. Counts follow their
            configured calendar. Fitted-period targets are supplied rows,
            including missing-valued rows. Forecasts extend beyond the inferred
            ``training_end``. Reporting adjustment is disabled.

        Returns
        -------
        PredictionData
            Independent predictive arguments, return sites, labeled targets, and
            fitted and output coordinates. Population size is retained from
            fitting. Inspect targets with ``output_rows``; use ``model.predict()``
            with the original fitting data to generate labeled predictions.
        """
        from pyrenew.modeldata.predict import _prepare_prediction

        return _prepare_prediction(
            self, self.training_end if end_date is None else end_date
        )


def prepare_model_data(
    model: MultiSignalModel,
    observations: Mapping[str, ObservationData],
    *,
    population_size: float,
    subpopulations: SubpopulationData | None = None,
) -> ModelData:
    """Prepare dated observations and population size for fitting a ``MultiSignalModel``.

    Parameters
    ----------
    model
        Model created by ``PyrenewBuilder``. Its initialization history, observation
        calendars, and population coverage determine array positions.
    observations
        ``ObservationData`` objects keyed by configured process name. Missing count
        processes are unobserved; measurements require rows establishing sensors.
        Invalid rows and duplicates raise errors.
    population_size
        Finite, positive total population size, retained for fitting and prediction.
        Integer and fractional values are accepted. Subpopulation sizes are
        determined by the fractions in ``subpopulations``.
    subpopulations
        Ordered population partition. Required for subpopulation latent models;
        optional with one entry for ``PopulationInfections``.

    Returns
    -------
    ModelData
        Arguments for ``model.run()``, inferred training bounds, and aligned
        observations, including the total population size. Supply sampler settings
        and random keys separately.

    Raises
    ------
    ValueError
        If population size is not finite and positive, no dated rows are supplied,
        or observation data fails validation.

    Notes
    -----
    The inclusive training window runs from the earliest supplied period start
    to the latest supplied period end across all processes. Daily counts and
    measurements use their observation date for both bounds. Weekly counts use
    the configured week-ending date and begin six days earlier.

    Rows with missing values contribute no likelihood but still determine these
    bounds. Keep them when masking values; remove rows before preparation to
    exclude their periods. Initialization history is added before ``training_start``
    using the model's initialization length.

    Reporting-adjusted counts contribute no likelihood for periods with zero
    reporting availability. Daily availability is the reporting-delay CDF aligned
    to the supplied cutoff; a weekly period is available if any of its days has
    a positive reporting proportion. Fixed PMFs supplied as ``DeterministicPMF``
    or ``DeterministicVariable`` determine these proportions. Other reporting
    random variables are not sampled during preparation: only periods entirely
    after the cutoff are excluded for those processes.

    Unavailable counts become NaN in regular fitting arrays and are omitted from
    irregular fitting arrays. Their original values and dates remain in
    ``aligned_observations``, with ``used_in_likelihood=False``, and remain targets
    for prediction. These exclusions do not change the training bounds.
    """
    if not isinstance(model, MultiSignalModel) or not isinstance(observations, Mapping):
        raise TypeError("Expected a MultiSignalModel and observation mapping")
    if not math.isfinite(population_size) or population_size <= 0:
        raise ValueError("population_size must be finite and greater than zero")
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
    dtype = jnp.asarray(0.0).dtype
    population_indices = (
        None
        if subpopulations is None
        else {name: i for i, name in enumerate(subpopulations.names)}
    )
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
        supplied_data[name] = supplied
        supplied_rows[name] = _observation_rows(
            name, process, supplied, population_indices, dtype
        )
    all_rows = [row for rows in supplied_rows.values() for row in rows]
    if not all_rows:
        raise ValueError(
            "At least one dated observation row is required to infer training bounds"
        )
    start = min(row.start for row in all_rows)
    end = max(row.end for row in all_rows)
    n_init = model.latent.n_initialization_points
    axis_start = _history_start(start, n_init)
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
        unavailable_period_ends: frozenset[date] = frozenset()
        if (
            isinstance(process, CountObservation)
            and process.right_truncation_rv is not None
        ):
            if cutoff is None:
                raise ValueError(
                    f"Observation {name!r}: reporting_cutoff_date is required"
                )
            reporting_offset = (cutoff - end).days
            unavailable_period_ends = _unavailable_reporting_periods(
                process, axis_start, len(daily), reporting_offset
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
            name=name,
            is_count=is_count,
            aggregate=process.infection_resolution() == "aggregate",
            period_days=process.aggregation_period
            if isinstance(process, CountObservation)
            else 1,
            regular=isinstance(process, CountObservation)
            and process.reporting_schedule == "regular",
            sites=MappingProxyType(
                {
                    suffix: process._sample_site_name(suffix)
                    for suffix in (
                        "obs",
                        "predicted",
                        "predicted_daily",
                        "prop_already_reported",
                    )
                }
            ),
            rows=rows,
            offset=offset,
            n_populations=n_populations,
            reporting_offset=reporting_offset,
            lookback_days=process.lookback_days(),
            sensor_labels=sensor_labels,
            sensor_indices=MappingProxyType(
                {label: i for i, label in enumerate(sensor_labels)}
            ),
            unavailable_period_ends=unavailable_period_ends,
        )
        records.append(record)
        kwargs[name] = (
            _count_arguments(record, len(daily), axis_start, record.rows, dtype=dtype)
            if is_count
            else _measurement_arguments(record, axis_start, record.rows)
        )
        if (
            isinstance(process, CountObservation)
            and process.reporting_schedule == "regular"
        ):
            lookup = {(row.end, row.population): row for row in record.rows}
            for empty_row in _calendar_rows(record, axis_start, n_periods):
                row = lookup.get((empty_row.end, empty_row.population), empty_row)
                aligned.append(_inspection_row(row, record, subpopulations, axis_start))
        else:
            aligned.extend(
                _inspection_row(row, record, subpopulations, axis_start)
                for row in record.rows
            )
    model.validate_data(**kwargs)
    temporal_outputs = model.latent._time_outputs(first_day_dow=start.weekday())
    for ascertainment in model.ascertainment_models.values():
        temporal_outputs += ascertainment._time_outputs(
            first_day_dow=axis_start.weekday()
        )
    site_coordinates = _latent_coordinates(
        temporal_outputs,
        daily_dates=daily,
        n_init=n_init,
        subpopulation_labels=(0,) if subpopulations is None else subpopulations.names,
    )
    labels = (0,) if subpopulations is None else subpopulations.names
    observed_coordinates: dict[str, _SiteCoordinates] = {}
    observed_values: dict[str, NDArray] = {}
    for record in records:
        all_coordinates = _observation_coordinates(
            record,
            daily_dates=daily,
            rows=record.rows,
            subpopulation_labels=labels,
        )
        site = record.sites["obs"]
        coords = all_coordinates[site]
        site_coordinates.update(all_coordinates)
        if not record.regular:
            site_coordinates[site] = _select_observation_rows(
                coords,
                tuple(
                    i
                    for i, row in enumerate(record.rows)
                    if _used_in_likelihood(row, record)
                ),
            )
        attrs = dict(coords.attributes)
        attrs.update(
            quantity="observed",
            description="Supplied observations, including missing and reporting-excluded values.",
        )
        observed_coordinates[site] = replace(coords, attributes=tuple(attrs.items()))
        values = np.full(coords.event_shape, np.nan)
        indices = (
            _row_grid_indices(record.rows, coords)
            if record.regular
            else tuple(range(len(record.rows)))
        )
        for index, row in zip(indices, record.rows):
            values.flat[index] = np.nan if row.value is None else row.value
        values.setflags(write=False)
        observed_values[site] = values
    return ModelData(
        _model_kwargs=_freeze_model_kwargs(kwargs),
        population_size=population_size,
        training_start=start,
        training_end=end,
        daily_dates=daily,
        subpopulations=subpopulations,
        _aligned_observations=pl.DataFrame(aligned, schema=ALIGNED_SCHEMA),
        _processes=tuple(records),
        _n_init=n_init,
        _temporal_outputs=temporal_outputs,
        _site_coordinates=MappingProxyType(site_coordinates),
        _observed_site_coordinates=MappingProxyType(observed_coordinates),
        _observed_values=MappingProxyType(observed_values),
    )
