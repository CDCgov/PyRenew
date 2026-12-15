"""Prepare model output dates, labels, and predictive arguments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from types import MappingProxyType

import jax.numpy as jnp
import polars as pl
from jax.typing import ArrayLike
from numpy.typing import NDArray
from numpyro.infer import MCMC
from xarray import DataTree

from pyrenew.modeldata.coordinates import (
    _latent_coordinates,
    _observation_coordinates,
    _SiteCoordinates,
)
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
from pyrenew.modeldata.types import (
    DateInput,
    SubpopulationData,
    _copy_model_kwargs,
    _date,
    _freeze_model_kwargs,
)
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


@dataclass(frozen=True)
class ModelOutputData:
    """Provides dates, labels, and predictive arguments for model outputs.

    Created by ``ModelData.for_output()`` to describe requested outputs before
    sampling. Fitting dates remain fixed; output dates extend through the requested
    endpoint. The object holds preparation information and contains no samples.
    ``population_size`` retains the total population used for fitting and is
    included in ``model_kwargs``. Unpack these arguments into
    ``model.posterior_predictive()``, supplying random keys and predictive settings
    separately.
    Metadata is immutable; argument and label dictionaries and output tables
    are returned as independent editable copies with shared immutable arrays.
    """

    _model_kwargs: Mapping[str, object] = field(repr=False)
    population_size: float
    return_sites: tuple[str, ...]
    training_start: date
    training_end: date
    end_date: date
    daily_dates: tuple[date, ...]
    subpopulations: SubpopulationData | None
    _sensor_labels: Mapping[str, tuple[str, ...]] = field(repr=False)
    _output_rows: pl.DataFrame = field(repr=False)
    _fitted_site_coordinates: Mapping[str, _SiteCoordinates] = field(repr=False)
    _prediction_site_coordinates: Mapping[str, _SiteCoordinates] = field(repr=False)
    _observed_site_coordinates: Mapping[str, _SiteCoordinates] = field(repr=False)
    _observed_values: Mapping[str, NDArray] = field(repr=False)

    @property
    def model_kwargs(self) -> dict[str, object]:
        """Return editable predictive arguments with shared immutable arrays.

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
        return dict(self._sensor_labels)

    @property
    def output_rows(self) -> pl.DataFrame:
        """Return an editable table of requested observation outputs.

        Returns
        -------
        polars.DataFrame
            Independent table sharing underlying column buffers until modified.
        """
        return self._output_rows.clone()

    def to_datatree(
        self,
        *,
        posterior: MCMC,
        predictions: Mapping[str, ArrayLike] | None = None,
        include_initialization: bool = False,
    ) -> DataTree:
        """Label fitted samples and supplied predictions with dates and populations.

        Parameters
        ----------
        posterior
            Fitted NumPyro MCMC object using this preparation's model and fitting data.
        predictions
            Optional predictive arrays with one leading axis containing flattened
            chains and retained draws, in the order returned by
            ``model.posterior_predictive()``. Subsets and additional sites are allowed.
        include_initialization
            Retain available initialization values on ``history_date`` and
            ``initialization_date``. By default, dated trajectories begin at the
            training start and initialization-only trajectories are omitted.
            Underlying sampled parameters remain available for diagnostics.

        Returns
        -------
        xarray.DataTree
            ``posterior``, ``sample_stats``, and original ``observed_data``, plus
            ``predictions`` when supplied. Sampling axes remain ``chain`` and
            ``draw``. Fitted results retain their endpoint; predictions use this
            request's endpoint. Count validity and fitting participation are
            separate auxiliary coordinates. This method does not execute the
            model, fit, or predict.

        Raises
        ------
        ValueError
            If sample counts, known event shapes, or shared coordinates disagree.

        Notes
        -----
        Conversion does not modify supplied samples. The returned tree is
        editable, but its sample arrays may share memory with the inputs and
        retain their writeability. In-place edits to shared writable arrays
        affect both objects. JAX samples are converted to host NumPy arrays;
        this may require a device transfer. Preserved observations are shared
        as read-only arrays.

        Use ``results.copy(deep=True)`` for independent, writable arrays before
        editing values. Date selection can return views that retain the full
        source buffer, including omitted initialization values.
        """
        from pyrenew.modeldata.arviz import _to_datatree

        return _to_datatree(
            self,
            posterior=posterior,
            predictions=predictions,
            include_initialization=include_initialization,
        )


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
    populations = data.subpopulations
    if populations is not None:
        kwargs["subpop_fractions"] = jnp.asarray(populations.fractions)
    prediction_coordinates = _latent_coordinates(
        data._temporal_outputs,
        daily_dates=daily,
        n_init=data._n_init,
        subpopulation_labels=(0,) if populations is None else populations.names,
    )
    return_sites: list[str] = []
    output: list[dict[str, object]] = []
    for record in data._processes:
        is_count = record.is_count
        aggregate = record.aggregate
        targets = list(record.rows)
        if is_count:
            n_periods = record.n_periods(len(daily))
            targets.extend(
                row
                for row in _calendar_rows(record, axis_start, n_periods)
                if row.start >= data.training_start and row.end > data.training_end
            )
        else:
            combinations = {(row.population, row.sensor) for row in record.rows}
            for day in _daily_dates(data.training_end + timedelta(days=1), end):
                targets.extend(
                    _Row(day, day, None, pop, sensor, None)
                    for pop, sensor in combinations
                )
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
        observation_coordinates = _observation_coordinates(
            record,
            daily_dates=daily,
            rows=tuple(targets),
            subpopulation_labels=(0,) if populations is None else populations.names,
        )
        prediction_coordinates.update(observation_coordinates)
        return_sites.extend(
            site
            for site, coordinates in observation_coordinates.items()
            if dict(coordinates.attributes).get("quantity") is not None
        )
        expected_keys = set()
        for row in targets:
            labels = _inspection_row(row, record, populations, axis_start)
            time = (row.end - axis_start).days
            index = (
                _period_index(time, record.offset, record.period_days)
                if is_count
                else time
            )
            expected_index: tuple[int, ...]
            if aggregate:
                expected_index = (index,)
            else:
                assert row.population is not None
                expected_index = (index, row.population)
            for quantity in ("expected", "posterior_predictive"):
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
    rows = pl.DataFrame(output, schema=OUTPUT_SCHEMA)
    fitted_only_sites = {
        record.sites["prop_already_reported"] for record in data._processes
    }
    return ModelOutputData(
        _model_kwargs=_freeze_model_kwargs(kwargs),
        population_size=data.population_size,
        return_sites=tuple(
            dict.fromkeys(
                (
                    *return_sites,
                    *(
                        site
                        for site, coordinates in prediction_coordinates.items()
                        if "initialization_date" not in coordinates.dimensions
                        and site not in fitted_only_sites
                    ),
                )
            )
        ),
        training_start=data.training_start,
        training_end=data.training_end,
        end_date=end,
        daily_dates=daily,
        subpopulations=populations,
        _sensor_labels=MappingProxyType(data.sensor_labels),
        _output_rows=rows,
        _fitted_site_coordinates=data._site_coordinates,
        _prediction_site_coordinates=MappingProxyType(prediction_coordinates),
        _observed_site_coordinates=data._observed_site_coordinates,
        _observed_values=data._observed_values,
    )
