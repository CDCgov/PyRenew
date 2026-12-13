"""Assign calendar dates and population labels to supported model outputs."""

from dataclasses import dataclass
from datetime import date, timedelta

from pyrenew.latent.temporal_processes import _TemporalOutput
from pyrenew.time import _temporal_period_calendar

type _CoordinateValues = tuple[date | str | int, ...]


@dataclass(frozen=True)
class _SiteCoordinates:
    """Event shape, dimensions, and immutable coordinate values for one site.

    Attributes
    ----------
    event_shape
        Array shape excluding sampling dimensions such as chain and draw.
    dimensions
        Dimension names in array-axis order.
    coordinates
        Coordinate tuples; ``coordinates[i]`` supplies labels for ``dimensions[i]``.
    auxiliary_coordinates
        Entries containing a coordinate name, its associated dimension names,
        and its values, such as period starts along the period-end dimension.
    """

    event_shape: tuple[int, ...]
    dimensions: tuple[str, ...]
    coordinates: tuple[_CoordinateValues, ...]
    auxiliary_coordinates: tuple[
        tuple[str, tuple[str, ...], _CoordinateValues], ...
    ] = ()


def _latent_coordinates(
    outputs: tuple[_TemporalOutput, ...],
    *,
    daily_dates: tuple[date, ...],
    n_init: int,
    subpopulation_labels: tuple[str | int, ...],
) -> dict[str, _SiteCoordinates]:
    """Assign dates and population labels to the supported latent outputs.

    Returns
    -------
    dict[str, _SiteCoordinates]
        Coordinates for latent outputs and the model's infection counts.
        Period boundaries include partial periods outside the requested dates.
    """
    date_ranges = {
        "history": ("date", daily_dates),
        "initialization": ("initialization_date", daily_dates[:n_init]),
        "rt_dates": ("rt_date", daily_dates[n_init:]),
    }
    count_outputs = (
        _TemporalOutput("latent_infections", "history", None),
        _TemporalOutput("latent_infections_by_subpop", "history", "subpopulation"),
    )
    result: dict[str, _SiteCoordinates] = {}
    for output in (*outputs, *count_outputs):
        dimension, dates = date_ranges[output.time_range]
        auxiliary: tuple[tuple[str, tuple[str, ...], _CoordinateValues], ...] = ()
        if output.period_size is not None:
            offset, n_periods = _temporal_period_calendar(
                len(dates),
                period_size=output.period_size,
                leading_days=output.leading_days,
            )
            starts = tuple(
                dates[0] + timedelta(days=offset + i * output.period_size)
                for i in range(n_periods)
            )
            dates = tuple(
                start + timedelta(days=output.period_size - 1) for start in starts
            )
            dimension = f"{output.site}_period_end"
            auxiliary = ((f"{output.site}_period_start", (dimension,), starts),)

        dimensions: tuple[str, ...] = (dimension,)
        coordinates: tuple[_CoordinateValues, ...] = (dates,)
        if output.population_dimension is not None:
            dimensions += (output.population_dimension,)
            labels = (
                (0,)
                if output.population_dimension == "single_process"
                else subpopulation_labels
            )
            coordinates += (labels,)
        result[output.site] = _SiteCoordinates(
            event_shape=tuple(len(values) for values in coordinates),
            dimensions=dimensions,
            coordinates=coordinates,
            auxiliary_coordinates=auxiliary,
        )
    return result
