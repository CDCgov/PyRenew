"""Prepare dated prediction requests and attach labels to predictive draws."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

import jax.numpy as jnp
import numpy as np
import polars as pl
from jax.typing import ArrayLike

from pyrenew.modeldata.prepare import (
    ModelData,
    _count_arguments,
    _daily_dates,
    _inspection_row,
    _measurement_arguments,
    _period_index,
    _Row,
    _row_order,
)
from pyrenew.modeldata.types import DateInput, SubpopulationData, _date
from pyrenew.observation.count_observations import CountObservation

OUTPUT_SCHEMA = {
    "observation": pl.String,
    "population": pl.String,
    "subpopulation": pl.String,
    "sensor": pl.String,
    "quantity": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
}
FRAME_SCHEMA = {"draw": pl.Int64, **OUTPUT_SCHEMA, "value": pl.Float64}


@dataclass(frozen=True)
class _Selection:
    """Identify one output row's predictive site and event-array position."""

    site: str
    indices: tuple[int, ...]
    sampled_count: bool


@dataclass
class PredictionData:
    """Arguments and labeled targets for model.posterior_predictive().

    Obtain this object with ModelData.for_prediction(). Pass return_sites through
    numpyro_predictive_args and unpack model_kwargs into posterior_predictive(),
    supplying the same population size used for fitting. output_rows lists the
    requested dates and quantities before sampling. training_start and training_end
    preserve the bounds inferred from the supplied observation periods, including
    rows with missing values. end_date is the requested prediction endpoint.
    """

    model_kwargs: dict[str, object]
    return_sites: tuple[str, ...]
    training_start: date
    training_end: date
    end_date: date
    daily_dates: tuple[date, ...]
    subpopulations: SubpopulationData | None
    sensor_labels: dict[str, tuple[str, ...]]
    output_rows: pl.DataFrame
    _shapes: dict[str, tuple[int, ...]] = field(repr=False)
    _selections: tuple[_Selection, ...] = field(repr=False)
    _rows: pl.DataFrame = field(repr=False)

    def to_frame(self, samples: Mapping[str, ArrayLike]) -> pl.DataFrame:
        """Label predictive draws using the dates and selections in this request.

        Parameters
        ----------
        samples
            Predictive site arrays with one leading draw dimension and the exact
            event shapes for this request. Required sites must share a draw count.
            Extra sites are ignored. Selected values must be finite; sampled
            counts must be nonnegative integers. Negative measurements are valid.

        Returns
        -------
        polars.DataFrame
            Draw, observation, population, subpopulation, sensor, quantity,
            period_start, period_end, and value columns. Rows follow draw, process,
            date, population, quantity, and sensor order. Empty results retain
            the same schema. Fitted-period observations are predictive samples.
        """
        arrays = {}
        n_draws = None
        for site, shape in self._shapes.items():
            if site not in samples:
                raise ValueError(f"Missing predictive site {site!r}")
            array = np.asarray(samples[site])
            if array.ndim != len(shape) + 1 or array.shape[1:] != shape:
                raise ValueError(
                    f"Site {site!r}: expected (draw, {shape}), got {array.shape}"
                )
            if n_draws is not None and array.shape[0] != n_draws:
                raise ValueError(f"Site {site!r}: inconsistent draw count")
            n_draws = array.shape[0]
            arrays[site] = array
        n_draws = 0 if n_draws is None else n_draws
        values = np.empty((n_draws, len(self._selections)), dtype=float)
        for i, selection in enumerate(self._selections):
            selected = arrays[selection.site][(slice(None), *selection.indices)]
            if not np.all(np.isfinite(selected)):
                context = (
                    f"Site {selection.site!r}, target {self._rows.row(i, named=True)}"
                )
                raise ValueError(f"{context}: selected values must be finite")
            if selection.sampled_count and np.any(
                (selected < 0) | (selected != np.floor(selected))
            ):
                context = (
                    f"Site {selection.site!r}, target {self._rows.row(i, named=True)}"
                )
                raise ValueError(
                    f"{context}: sampled counts must be nonnegative integers"
                )
            values[:, i] = selected
        if not n_draws or not self._selections:
            return pl.DataFrame(schema=FRAME_SCHEMA)
        rows = self._rows[np.tile(np.arange(self._rows.height), n_draws)]
        return rows.with_columns(
            pl.Series(
                "draw", np.repeat(np.arange(n_draws), self._rows.height), dtype=pl.Int64
            ),
            pl.Series("value", values.ravel(), dtype=pl.Float64),
        ).select(list(FRAME_SCHEMA))


def _prepare_prediction(data: ModelData, end_date: DateInput) -> PredictionData:
    """Build independent arguments and output selections from prepared records.

    Returns
    -------
    PredictionData
        Arguments and selected output positions for the requested horizon.
    """
    try:
        end = _date(end_date)
    except (TypeError, ValueError) as error:
        raise type(error)(f"end_date: {error}") from error
    if end < data.training_end:
        raise ValueError("end_date must be on or after training_end")
    axis_start = data.training_start - timedelta(days=data._n_init)
    daily = _daily_dates(axis_start, end)
    kwargs: dict[str, object] = {
        "n_days_post_init": (end - data.training_start).days + 1,
        "obs_start_date": data.training_start,
    }
    populations = data._populations
    if populations is not None:
        kwargs["subpop_fractions"] = jnp.asarray(populations.fractions)
    shapes: dict[str, tuple[int, ...]] = {}
    selections: list[_Selection] = []
    output: list[dict[str, object]] = []
    for record in data._processes:
        process = record.process
        is_count = isinstance(process, CountObservation)
        aggregate = process.infection_resolution() == "aggregate"
        targets = list(record.rows)
        if isinstance(process, CountObservation):
            offset, n_periods = process.count_calendar(len(daily), axis_start.weekday())
            for period in range(n_periods):
                start = axis_start + timedelta(
                    days=offset + period * process.aggregation_period
                )
                stop = start + timedelta(days=process.aggregation_period - 1)
                if start >= data.training_start and stop > data.training_end:
                    for pop in [None] if aggregate else range(record.n_populations):
                        targets.append(_Row(start, stop, None, pop, None, None))
            shape = (n_periods,) if aggregate else (n_periods, record.n_populations)
        else:
            combinations = {(row.population, row.sensor) for row in record.rows}
            for day in _daily_dates(data.training_end + timedelta(days=1), end):
                targets.extend(
                    _Row(day, day, None, pop, sensor, None)
                    for pop, sensor in combinations
                )
            shape = (len(daily), record.n_populations)
        targets.sort(key=_row_order)
        kwargs[record.name] = (
            _count_arguments(
                record, len(daily), axis_start, tuple(targets), prediction=True
            )
            if is_count
            else _measurement_arguments(
                record, axis_start, tuple(targets), prediction=True
            )
        )
        predicted_site, observed_site = f"{record.name}_predicted", f"{record.name}_obs"
        regular = (
            isinstance(process, CountObservation)
            and process.reporting_schedule == "regular"
        )
        shapes[predicted_site] = shape
        shapes[observed_site] = shape if regular else (len(targets),)
        predicted_keys = set()
        for i, row in enumerate(targets):
            labels = _inspection_row(row, record, populations, axis_start)
            time = (row.end - axis_start).days
            index = (
                _period_index(time, record.offset, process.aggregation_period)
                if isinstance(process, CountObservation)
                else time
            )
            if aggregate:
                predicted_index = (index,)
            else:
                assert row.population is not None
                predicted_index = (index, row.population)
            for quantity, site in (
                ("predicted", predicted_site),
                ("observed", observed_site),
            ):
                if quantity == "predicted":
                    if predicted_index in predicted_keys:
                        continue
                    predicted_keys.add(predicted_index)
                output.append(
                    {
                        **{
                            key: quantity if key == "quantity" else labels[key]
                            for key in OUTPUT_SCHEMA
                        },
                        "sensor": None if quantity == "predicted" else row.sensor,
                    }
                )
                indices = (
                    (i,) if quantity == "observed" and not regular else predicted_index
                )
                selections.append(
                    _Selection(site, indices, is_count and quantity == "observed")
                )
    rows = pl.DataFrame(output, schema=OUTPUT_SCHEMA)
    return PredictionData(
        kwargs,
        tuple(shapes),
        data.training_start,
        data.training_end,
        end,
        daily,
        populations,
        {r.name: r.sensor_labels for r in data._processes},
        rows.clone(),
        shapes,
        tuple(selections),
        rows,
    )
