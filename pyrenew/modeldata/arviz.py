"""Convert fitted samples and predictions to dated ArviZ datasets."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING

import arviz_base as az
import numpy as np
import xarray as xr
from jax.typing import ArrayLike
from numpy.typing import NDArray
from numpyro.infer import MCMC

from pyrenew.modeldata.coordinates import _CoordinateValues, _SiteCoordinates

if TYPE_CHECKING:
    from pyrenew.modeldata.output import ModelOutputData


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
    if record is None:
        dimensions = tuple(
            f"{site}_dim_{i}" for i in range(values.ndim - len(sample_dims))
        )
        coordinates = {
            name: np.arange(size)
            for name, size in zip(dimensions, values.shape[len(sample_dims) :])
        }
        attributes: dict[str, str] = {}
    else:
        dimensions = record.dimensions
        coordinates = {
            name: _coordinate_array(
                labels,
                dated=(
                    name in ("date", "rt_date", "initialization_date")
                    or (i == 0 and record.period_selection is not None)
                ),
            )
            for i, (name, labels) in enumerate(zip(dimensions, record.coordinates))
        }
        attributes = dict(record.attributes)
    coordinates.update(
        {dim: np.arange(size) for dim, size in zip(sample_dims, values.shape)}
    )
    array = xr.DataArray(
        values,
        dims=sample_dims + dimensions,
        coords=coordinates,
        name=site,
        attrs=attributes,
    )
    if record is not None:
        for name, dims, labels in record.auxiliary_coordinates:
            array = array.assign_coords(
                {
                    name: (
                        dims,
                        _coordinate_array(
                            labels,
                            dated=name.endswith(
                                ("_date", "_period_start", "_period_end")
                            ),
                        ),
                    )
                }
            )
    return array


def _select_dates(
    array: xr.DataArray,
    record: _SiteCoordinates | None,
    *,
    training_start: date,
    include_initialization: bool,
) -> xr.DataArray | None:
    """Select the requested coverage and give distinct daily calendars distinct names.

    Returns
    -------
    xarray.DataArray or None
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
        array = array.isel(
            {dimension: boundary.values >= np.datetime64(training_start)}
        )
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
            available = ~np.isnan(
                expected.reshape((*sample_shape, -1))[..., metadata.expected_indices]
            )
            valid = available.reshape(sample_shape + record.event_shape)
        else:
            available = np.asarray(metadata.available, dtype=bool).reshape(
                record.event_shape
            )
            valid = np.broadcast_to(available, sample_shape + record.event_shape)
        array = array.assign_coords({f"{site}__valid": (array.dims, valid)})
    return array


def _check_coordinates(arrays: Mapping[str, xr.DataArray], group: str) -> None:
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
) -> xr.Dataset:
    """Label and select each variable before assembling a group with shared coordinates.

    Returns
    -------
    xarray.Dataset
        Selected samples or observations with consistent shared coordinates.
    """
    _validate_shapes(arrays, records, group, sample_shape)
    variables: dict[str, xr.DataArray] = {}
    for site, values in arrays.items():
        record = records.get(site)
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
    _check_coordinates(variables, group)
    dataset = xr.Dataset(variables)
    if sample_shape and not variables:
        dataset = dataset.assign_coords(
            chain=np.arange(sample_shape[0]), draw=np.arange(sample_shape[1])
        )
    return dataset


def _to_datatree(
    output: ModelOutputData,
    *,
    posterior: MCMC,
    predictions: Mapping[str, ArrayLike] | None,
    include_initialization: bool,
) -> xr.DataTree:
    """Export fitted samples, diagnostics, original observations, and supplied predictions.

    Returns
    -------
    xarray.DataTree
        Independent fitted, observed, and optional prediction groups.
    """
    samples = {
        site: np.asarray(values)
        for site, values in posterior.get_samples(group_by_chain=True).items()
    }
    if not samples:
        raise ValueError("posterior: no retained sample sites")
    sample_shape = next(iter(samples.values())).shape[:2]
    if len(sample_shape) != 2 or any(size == 0 for size in sample_shape):
        raise ValueError(
            f"posterior: expected nonempty (chain, draw) axes, got {sample_shape}"
        )
    _validate_shapes(
        samples, output._fitted_site_coordinates, "posterior", sample_shape
    )
    source_dims = {
        site: [f"{site}_source_dim_{i}" for i in range(values.ndim - 2)]
        for site, values in samples.items()
    }
    for site, record in output._fitted_site_coordinates.items():
        source_dims.setdefault(
            site, [f"{site}_source_dim_{i}" for i in range(len(record.event_shape))]
        )
    converted = az.from_numpyro(
        posterior,
        dims=source_dims,
        pred_dims={},
        sample_dims=["chain", "draw"],
        log_likelihood=False,
    )
    population = None if output.subpopulations is None else output.subpopulations.name
    fitted = {
        str(site): array.values
        for site, array in converted["posterior"].data_vars.items()
    }
    groups = {
        "posterior": _label_dataset(
            fitted,
            output._fitted_site_coordinates,
            group="posterior",
            sample_shape=sample_shape,
            training_start=output.training_start,
            include_initialization=include_initialization,
            population=population,
        ),
        "sample_stats": converted["sample_stats"].to_dataset(),
        "observed_data": _label_dataset(
            output._observed_values,
            output._observed_site_coordinates,
            group="observed_data",
            sample_shape=(),
            training_start=output.training_start,
            include_initialization=include_initialization,
            population=population,
        ),
    }
    if predictions is not None:
        flat = {site: np.asarray(values) for site, values in predictions.items()}
        _validate_shapes(
            flat,
            output._prediction_site_coordinates,
            "predictions",
            (int(np.prod(sample_shape)),),
        )
        arrays = {
            site: values.reshape(sample_shape + values.shape[1:])
            for site, values in flat.items()
        }
        labeled = _label_dataset(
            arrays,
            output._prediction_site_coordinates,
            group="predictions",
            sample_shape=sample_shape,
            training_start=output.training_start,
            include_initialization=include_initialization,
            population=population,
        )
        prediction_tree = az.from_dict(
            {
                "predictions": {
                    str(site): array.values for site, array in labeled.data_vars.items()
                }
            },
            pred_dims={
                str(site): list(array.dims[2:])
                for site, array in labeled.data_vars.items()
            },
            pred_coords={
                str(name): coord.values
                for name, coord in labeled.coords.items()
                if name in labeled.dims
            },
            sample_dims=["chain", "draw"],
        )
        dataset = (
            prediction_tree["predictions"].to_dataset().assign_coords(labeled.coords)
        )
        for variable in labeled.data_vars:
            dataset[variable].attrs.update(labeled[variable].attrs)
        groups["predictions"] = dataset
    result = xr.DataTree.from_dict(groups)
    result.attrs.update(
        training_start=output.training_start.isoformat(),
        training_end=output.training_end.isoformat(),
    )
    if predictions is not None:
        result.attrs["prediction_end"] = output.end_date.isoformat()
    return result
