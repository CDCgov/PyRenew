"""Convert fitted samples and predictions to dated ArviZ datasets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING

import arviz_base as az
import numpy as np
import numpyro
import xarray as xr
from jax.typing import ArrayLike
from numpy.typing import NDArray
from numpyro.infer import MCMC

from pyrenew.modeldata.coordinates import _CoordinateValues, _SiteCoordinates

if TYPE_CHECKING:
    from pyrenew.modeldata.predict import PredictionData

    from pyrenew.modeldata.prepare import ModelData


def _posterior_samples(
    posterior: MCMC,
) -> tuple[Mapping[str, ArrayLike], tuple[int, ...]]:
    """Read retained samples and validate their chain and draw axes.

    Returns
    -------
    tuple[Mapping[str, ArrayLike], tuple[int, ...]]
        Stored samples and their chain/draw shape, without NumPy conversion.
    """
    try:
        samples = posterior.get_samples(group_by_chain=True)
    except AssertionError as error:
        if str(error) != "`run` must be called before `get_samples`.":
            raise
        raise ValueError(
            "No posterior samples available. Fit the model with model.run() "
            "before converting results or generating predictions."
        ) from error
    if not samples:
        raise ValueError("posterior: no retained sample sites; fit with model.run()")
    sample_shape = np.shape(next(iter(samples.values())))[:2]
    if len(sample_shape) != 2 or any(size == 0 for size in sample_shape):
        raise ValueError(
            f"posterior: expected nonempty (chain, draw) axes, got {sample_shape}"
        )
    for site, values in samples.items():
        axes = np.shape(values)[:2]
        if axes != sample_shape:
            raise ValueError(
                f"posterior, site {site!r}: expected sample axes {sample_shape}, got {axes}"
            )
    return samples, sample_shape


def _require_posterior(
    posterior: MCMC | None,
) -> tuple[MCMC, Mapping[str, ArrayLike], tuple[int, ...]]:
    """Require a fit with nonempty retained samples.

    Returns
    -------
    tuple[MCMC, Mapping[str, ArrayLike], tuple[int, ...]]
        The fitted sampler, retained samples, and validated chain/draw shape.
    """
    if posterior is None:
        raise ValueError(
            "No posterior samples available. Fit the model with model.run() "
            "before converting results or generating predictions."
        )
    samples, sample_shape = _posterior_samples(posterior)
    return posterior, samples, sample_shape


def _validate_selection(
    sites: Sequence[str] | None,
    available: Mapping[str, ArrayLike] | None,
    group: str,
) -> tuple[str, ...] | None:
    """Validate exact site names, optionally checking their availability.

    Returns
    -------
    tuple[str, ...] or None
        Unique requested names in order, or None for all available names.
    """
    if sites is None:
        return None
    if isinstance(sites, (str, bytes)) or not isinstance(sites, Sequence):
        raise TypeError(f"{group}_sites must be a sequence of site names, not a string")
    if any(not isinstance(site, str) for site in sites):
        raise TypeError(f"{group}_sites must contain only strings")
    names = tuple(dict.fromkeys(sites))
    if available is not None:
        missing = [site for site in names if site not in available]
        if missing:
            raise ValueError(
                f"{group}: requested sites are absent from samples: {missing}"
            )
    return names


def _coordinate_array(values: _CoordinateValues, *, dated: bool = False) -> NDArray:
    """Convert calendar labels to NumPy datetimes and retain other label types.

    Returns
    -------
    numpy.ndarray
        Calendar or categorical coordinate values.
    """
    if dated or (values and isinstance(values[0], date)):
        return np.asarray(values, dtype="datetime64[D]")
    return np.asarray(values, dtype=None if values else np.int64)


def _validate_shapes(
    arrays: Mapping[str, NDArray],
    records: Mapping[str, _SiteCoordinates],
    group: str,
    sample_shape: tuple[int, ...],
) -> None:
    """Reject mismatched sample axes and known event shapes before selecting dates."""
    for site, array in arrays.items():
        record = records.get(site)
        event_shape = (
            record.event_shape
            if record is not None
            else array.shape[len(sample_shape) :]
        )
        expected = sample_shape + event_shape
        if array.shape != expected:
            raise ValueError(
                f"{group}, site {site!r}: expected shape {expected}, got {array.shape}"
            )


def _site_coordinates(
    site: str,
    event_shape: tuple[int, ...],
    record: _SiteCoordinates | None,
) -> dict[str, xr.Variable]:
    """Build and validate event coordinates without labeling sample values.

    Returns
    -------
    dict[str, xarray.Variable]
        Source coordinates matching the site's event dimensions and shape.
    """
    if record is None:
        dimensions = tuple(f"{site}_dim_{i}" for i in range(len(event_shape)))
        coordinates = {
            name: xr.Variable((name,), np.arange(size))
            for name, size in zip(dimensions, event_shape)
        }
    else:
        dimensions = record.dimensions
        coordinates = {
            name: xr.Variable(
                (name,),
                _coordinate_array(
                    labels,
                    dated=(
                        name in ("date", "rt_date", "initialization_date")
                        or (i == 0 and record.period_selection is not None)
                    ),
                ),
            )
            for i, (name, labels) in enumerate(zip(dimensions, record.coordinates))
        }
        for name, dims, labels in record.auxiliary_coordinates:
            coordinates[name] = xr.Variable(
                dims,
                _coordinate_array(
                    labels,
                    dated=name.endswith(("_date", "_period_start", "_period_end")),
                ),
            )
    sizes = dict(zip(dimensions, event_shape, strict=True))
    for name, coordinate in coordinates.items():
        if any(
            dim not in sizes for dim in coordinate.dims
        ) or coordinate.shape != tuple(sizes[dim] for dim in coordinate.dims):
            raise ValueError(
                f"site {site!r}: coordinate {name!r} does not match event shape {event_shape}"
            )
    return coordinates


def _site_array(
    site: str,
    values: NDArray,
    record: _SiteCoordinates | None,
    *,
    sample_dims: tuple[str, ...],
) -> xr.DataArray:
    """Attach source coordinates to one site without aligning it to other sites.

    Returns
    -------
    xarray.DataArray
        Unselected values with source dimensions, labels, and attributes.
    """
    coordinates = _site_coordinates(site, values.shape[len(sample_dims) :], record)
    dimensions = record.dimensions if record is not None else tuple(coordinates)
    coordinates.update(
        {
            dim: xr.Variable((dim,), np.arange(size))
            for dim, size in zip(sample_dims, values.shape)
        }
    )
    return xr.DataArray(
        values,
        dims=sample_dims + dimensions,
        coords=coordinates,
        name=site,
        attrs={} if record is None else dict(record.attributes),
    )


def _select_dates[T: (xr.DataArray, xr.Dataset)](
    array: T,
    record: _SiteCoordinates | None,
    *,
    training_start: date,
    include_initialization: bool,
) -> T | None:
    """Select the requested coverage and give distinct daily calendars distinct names.

    Returns
    -------
    xarray.DataArray or xarray.Dataset or None
        Selected values, or None for an omitted initialization-only trajectory.
    """
    if record is None or not record.dimensions:
        return array
    dimension = record.dimensions[0]
    if dimension == "initialization_date" and not include_initialization:
        return None
    if dimension in ("date", "rt_date", "initialization_date"):
        if not include_initialization:
            array = array.sel({dimension: slice(np.datetime64(training_start), None)})
        target = (
            "history_date"
            if dimension == "date" and include_initialization
            else "date"
            if dimension == "rt_date"
            else dimension
        )
        if target != dimension:
            array = array.rename({dimension: target})
    elif record.period_selection is not None and not include_initialization:
        boundary = (
            array[dimension]
            if record.period_selection == "overlap"
            else array[record.auxiliary_coordinates[0][0]]
        )
        start = int(np.searchsorted(boundary.values, np.datetime64(training_start)))
        array = array.isel({dimension: slice(start, None)})
    return array


def _attach_observation_metadata(
    array: xr.DataArray,
    site: str,
    record: _SiteCoordinates,
    arrays: Mapping[str, NDArray],
    sample_shape: tuple[int, ...],
) -> xr.DataArray:
    """Attach fitting participation and per-sample generated-count validity.

    Returns
    -------
    xarray.DataArray
        Values with auxiliary masks on their source dimensions.
    """
    metadata = record.observation
    if metadata is None:
        return array
    used = np.asarray(metadata.used_in_likelihood, dtype=bool).reshape(
        record.event_shape
    )
    array = array.assign_coords(
        {f"{site}__used_in_likelihood": (record.dimensions, used)}
    )
    if sample_shape and metadata.expected_site is not None:
        expected = arrays.get(metadata.expected_site)
        if expected is not None:
            if metadata.expected_indices is None:
                valid = ~np.isnan(expected)
            else:
                available = ~np.isnan(
                    expected.reshape((*sample_shape, -1))[
                        ..., metadata.expected_indices
                    ]
                )
                valid = available.reshape(sample_shape + record.event_shape)
        else:
            available = np.asarray(metadata.available, dtype=bool).reshape(
                record.event_shape
            )
            valid = np.broadcast_to(available, sample_shape + record.event_shape)
        array = array.assign_coords({f"{site}__valid": (array.dims, valid)})
    return array


def _check_coordinates(
    arrays: Mapping[str, xr.DataArray | xr.Dataset], group: str
) -> None:
    """Reject shared names with unequal labels before xarray can align or pad values."""
    coordinates: dict[str, xr.DataArray] = {}
    for site, array in arrays.items():
        for name, coordinate in array.coords.items():
            if name in arrays:
                raise ValueError(
                    f"{group}, site {site!r}: coordinate {name!r} conflicts with a site name"
                )
            previous = coordinates.get(str(name))
            if previous is not None and (
                previous.dims != coordinate.dims
                or not previous.variable.equals(coordinate.variable)
            ):
                raise ValueError(
                    f"{group}, site {site!r}: conflicting coordinate {name!r}; expected shape {previous.shape} and matching labels, got {coordinate.shape}"
                )
            coordinates[str(name)] = coordinate


def _label_dataset(
    arrays: Mapping[str, NDArray],
    records: Mapping[str, _SiteCoordinates],
    *,
    group: str,
    training_start: date,
    include_initialization: bool,
    sample_shape: tuple[int, ...],
    population: str | None,
    export_sites: Sequence[str] | None = None,
) -> xr.Dataset:
    """Label and select each variable before assembling a group with shared coordinates.

    Returns
    -------
    xarray.Dataset
        Selected samples or observations with consistent shared coordinates.
    """
    _validate_shapes(arrays, records, group, sample_shape)
    export_names = None if export_sites is None else set(export_sites)
    variables: dict[str, xr.DataArray] = {}
    auxiliary: dict[str, xr.Dataset] = {}
    for site, values in arrays.items():
        record = records.get(site)
        if export_names is not None and site not in export_names:
            coordinates = xr.Dataset(
                coords=_site_coordinates(
                    site, values.shape[len(sample_shape) :], record
                )
            )
            selected_coordinates = _select_dates(
                coordinates,
                record,
                training_start=training_start,
                include_initialization=include_initialization,
            )
            if selected_coordinates is not None:
                auxiliary[site] = selected_coordinates
            continue
        array = _site_array(
            site, values, record, sample_dims=("chain", "draw") if sample_shape else ()
        )
        if record is not None:
            array = _attach_observation_metadata(
                array, site, record, arrays, sample_shape
            )
        selected = _select_dates(
            array,
            record,
            training_start=training_start,
            include_initialization=include_initialization,
        )
        if selected is not None:
            if population is not None:
                selected.attrs["population"] = population
            variables[site] = selected
    _check_coordinates({**variables, **auxiliary}, group)
    dataset = xr.Dataset(variables)
    if sample_shape and not variables:
        dataset = dataset.assign_coords(
            chain=np.arange(sample_shape[0]), draw=np.arange(sample_shape[1])
        )
    return dataset


def _sample_stats(posterior: MCMC, sample_shape: tuple[int, ...]) -> xr.Dataset:
    """Label retained sampler diagnostics using ArviZ names and transformations.

    Returns
    -------
    xarray.Dataset
        Available diagnostics on the posterior's chain and draw axes.
    """
    names = {
        "potential_energy": "lp",
        "adapt_state.step_size": "step_size",
        "num_steps": "n_steps",
        "accept_prob": "acceptance_rate",
    }
    statistics: dict[str, NDArray] = {}
    for name, value in posterior.get_extra_fields(group_by_chain=True).items():
        if isinstance(value, (dict, tuple)):
            continue
        values = np.asarray(value)
        statistics[names.get(name, name)] = (
            -values if name == "potential_energy" else values
        )
        if name == "num_steps":
            depth = np.log2(values).astype(int) + 1
            statistics["tree_depth"] = depth
            max_depth = getattr(posterior.sampler, "_max_tree_depth", None)
            if isinstance(max_depth, tuple):
                max_depth = max_depth[1]
            if max_depth is not None:
                statistics["reached_max_tree_depth"] = depth >= max_depth
    _validate_shapes(statistics, {}, "sample_stats", sample_shape)
    coordinates = dict(zip(("chain", "draw"), map(np.arange, sample_shape)))
    return az.dict_to_dataset(
        statistics,
        inference_library=numpyro,
        sample_dims=["chain", "draw"],
        coords=coordinates,
    ).assign_coords(coordinates)


def _sample_dataset(
    samples: Mapping[str, ArrayLike],
    records: Mapping[str, _SiteCoordinates],
    *,
    sites: Sequence[str] | None,
    group: str,
    sample_shape: tuple[int, ...],
    training_start: date,
    include_initialization: bool,
    population: str | None,
) -> xr.Dataset:
    """Convert selected samples and the expected values required for their flags.

    Returns
    -------
    xarray.Dataset
        Selected variables with validated labels and observation flags.
    """
    names = _validate_selection(
        sites, samples, "prediction" if group == "predictions" else group
    )
    selected = tuple(
        site
        for site in (samples if names is None else names)
        if include_initialization
        or site not in records
        or "initialization_date" not in records[site].dimensions
    )
    required = dict.fromkeys(selected)
    for site in selected:
        record = records.get(site)
        if record is not None and record.observation is not None:
            expected = record.observation.expected_site
            if expected is not None and expected in samples:
                required[expected] = None
    arrays = {site: np.asarray(samples[site]) for site in required}
    if group == "predictions":
        _validate_shapes(arrays, records, group, (int(np.prod(sample_shape)),))
        arrays = {
            site: values.reshape(sample_shape + values.shape[1:])
            for site, values in arrays.items()
        }
    return _label_dataset(
        arrays,
        records,
        group=group,
        sample_shape=sample_shape,
        training_start=training_start,
        include_initialization=include_initialization,
        population=population,
        export_sites=selected,
    )


def _to_datatree(
    data: ModelData,
    *,
    posterior: MCMC,
    retained_samples: tuple[Mapping[str, ArrayLike], tuple[int, ...]] | None = None,
    prediction: PredictionData | None = None,
    predictions: Mapping[str, ArrayLike] | None = None,
    posterior_sites: Sequence[str] | None = None,
    prediction_sites: Sequence[str] | None = None,
    include_initialization: bool = False,
) -> xr.DataTree:
    """Export fitted samples, diagnostics, observations, and optional predictions.

    Returns
    -------
    xarray.DataTree
        Independent fitted, observed, and optional prediction groups.
    """
    if predictions is not None and prediction is None:
        raise ValueError("predictions require PredictionData")
    samples, sample_shape = (
        _posterior_samples(posterior) if retained_samples is None else retained_samples
    )
    population = None if data.subpopulations is None else data.subpopulations.name
    groups = {
        "posterior": _sample_dataset(
            samples,
            data._site_coordinates,
            sites=posterior_sites,
            group="posterior",
            sample_shape=sample_shape,
            training_start=data.training_start,
            include_initialization=include_initialization,
            population=population,
        ),
        "sample_stats": _sample_stats(posterior, sample_shape),
        "observed_data": _label_dataset(
            data._observed_values,
            data._observed_site_coordinates,
            group="observed_data",
            sample_shape=(),
            training_start=data.training_start,
            include_initialization=include_initialization,
            population=population,
        ),
    }
    if predictions is not None:
        assert prediction is not None
        groups["predictions"] = _sample_dataset(
            predictions,
            prediction._prediction_site_coordinates,
            sites=prediction_sites,
            group="predictions",
            sample_shape=sample_shape,
            training_start=data.training_start,
            include_initialization=include_initialization,
            population=population,
        )
    result = xr.DataTree.from_dict(groups)
    result.attrs.update(
        training_start=data.training_start.isoformat(),
        training_end=data.training_end.isoformat(),
    )
    if predictions is not None:
        assert prediction is not None
        result.attrs["prediction_end"] = prediction.end_date.isoformat()
    return result
