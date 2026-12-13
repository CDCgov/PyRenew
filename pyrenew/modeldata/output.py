"""Prepare model output dates and labels and convert predictive samples into tables."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

import jax.numpy as jnp
import numpy as np
import polars as pl
from jax.typing import ArrayLike

from pyrenew.modeldata.coordinates import _latent_coordinates, _SiteCoordinates
from pyrenew.modeldata.prepare import (
    ModelData,
    _calendar_rows,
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
from pyrenew.time import _history_start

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
    """Identifies the value to extract from each predictive sample for one output row."""

    site: str
    indices: tuple[int, ...]
    sampled_count: bool


@dataclass
class ModelOutputData:
    """Provides dates, labels, and predictive arguments for model outputs.

    Adds dates, population names, and sensor labels to the resulting samples.

    Obtain this object with ``ModelData.for_output()``. Preparation does not sample
    the model. The endpoint defaults to the fitting endpoint. Pass ``return_sites``
    through ``numpyro_predictive_args`` and unpack ``model_kwargs`` into
    ``posterior_predictive()``, supplying the same population size used for fitting.
    ``output_rows`` lists the requested dates and quantities before sampling,
    using the same ``expected`` and ``posterior_predictive`` labels as ``to_frame()``.
    ``training_start`` and ``training_end`` retain the fitting bounds (see
    ``prepare_model_data()``); ``end_date`` is the requested output endpoint.
    Fitted temporal coordinates retain their original dates; prediction
    coordinates extend through ``end_date`` using the prepared configuration.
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
    _fitted_site_coordinates: dict[str, _SiteCoordinates] = field(repr=False)
    _prediction_site_coordinates: dict[str, _SiteCoordinates] = field(repr=False)

    def to_frame(self, samples: Mapping[str, ArrayLike]) -> pl.DataFrame:
        """Label predictive draws using the dates and selections in this request.

        Parameters
        ----------
        samples
            Posterior predictive site arrays with one leading draw dimension and
            the exact event shapes for this request. Required sites must share a draw count.
            Extra sites are ignored. Selected values must be finite; sampled
            counts must be nonnegative integers. Negative measurements are valid.

        Returns
        -------
        polars.DataFrame
            ``draw``, ``observation``, ``population``, ``subpopulation``, ``sensor``,
            ``quantity``, ``period_start``, ``period_end``, and ``value`` columns.
            Rows follow draw, process, date, population, quantity, and sensor order.
            Empty results retain the same schema. ``quantity="expected"`` labels
            conditional count means or underlying measurement signals before noise
            and sensor offsets. ``quantity="posterior_predictive"`` labels generated
            observations, including for dates within the fitted period.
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


def _prepare_output(data: ModelData, end_date: DateInput) -> ModelOutputData:
    """Build independent arguments and output selections from prepared records.

    Returns
    -------
    ModelOutputData
        Arguments and selected output positions for the requested horizon.
    """
    try:
        end = _date(end_date)
    except (TypeError, ValueError) as error:
        raise type(error)(f"end_date: {error}") from error
    if end < data.training_end:
        raise ValueError("end_date must be on or after training_end")
    axis_start = _history_start(data.training_start, data._n_init)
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
            _, n_periods = process.count_calendar(len(daily), axis_start.weekday())
            targets.extend(
                row
                for row in _calendar_rows(record, axis_start, n_periods)
                if row.start >= data.training_start and row.end > data.training_end
            )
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
        expected_site = process._sample_site_name("predicted")
        posterior_predictive_site = process._sample_site_name("obs")
        regular = (
            isinstance(process, CountObservation)
            and process.reporting_schedule == "regular"
        )
        shapes[expected_site] = shape
        shapes[posterior_predictive_site] = shape if regular else (len(targets),)
        expected_keys = set()
        for i, row in enumerate(targets):
            labels = _inspection_row(row, record, populations, axis_start)
            time = (row.end - axis_start).days
            index = (
                _period_index(time, record.offset, process.aggregation_period)
                if isinstance(process, CountObservation)
                else time
            )
            if aggregate:
                expected_index = (index,)
            else:
                assert row.population is not None
                expected_index = (index, row.population)
            for quantity, site in (
                ("expected", expected_site),
                ("posterior_predictive", posterior_predictive_site),
            ):
                if quantity == "expected":
                    if expected_index in expected_keys:
                        continue
                    expected_keys.add(expected_index)
                output.append(
                    {
                        **{
                            key: quantity if key == "quantity" else labels[key]
                            for key in OUTPUT_SCHEMA
                        },
                        "sensor": None if quantity == "expected" else row.sensor,
                    }
                )
                indices = (
                    (i,)
                    if quantity == "posterior_predictive" and not regular
                    else expected_index
                )
                selections.append(
                    _Selection(
                        site, indices, is_count and quantity == "posterior_predictive"
                    )
                )
    rows = pl.DataFrame(output, schema=OUTPUT_SCHEMA)
    return ModelOutputData(
        model_kwargs=kwargs,
        return_sites=tuple(shapes),
        training_start=data.training_start,
        training_end=data.training_end,
        end_date=end,
        daily_dates=daily,
        subpopulations=populations,
        sensor_labels={r.name: r.sensor_labels for r in data._processes},
        output_rows=rows.clone(),
        _shapes=shapes,
        _selections=tuple(selections),
        _rows=rows,
        _fitted_site_coordinates=data._site_coordinates.copy(),
        _prediction_site_coordinates=_latent_coordinates(
            data._temporal_outputs,
            daily_dates=daily,
            n_init=data._n_init,
            subpopulation_labels=(0,) if populations is None else populations.names,
        ),
    )
