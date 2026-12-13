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

    Parameters
    ----------
    outputs
        Explicit site descriptions from the infection process's ``_time_outputs()``
        method, including any weekly/coarse outputs. Dates are not inferred from
        site names or array lengths.
    daily_dates
        Inclusive daily calendar from initialization start through the fitting or
        requested output endpoint. The first ``n_init`` entries are initialization
        days; the remaining entries begin at the observation start.
    n_init
        Number of initialization days at the beginning of ``daily_dates``.
    subpopulation_labels
        Population labels in model order. Callers supply ``(0,)`` for an unnamed
        single population, or the supplied names, including a named singleton.

    Returns
    -------
    dict[str, _SiteCoordinates]
        Coordinates for latent outputs and the model's infection counts.
        Period boundaries include partial periods outside the requested dates.

    Notes
    -----
    Daily output descriptions select these time ranges and dimension names:

    - ``history`` uses ``daily_dates`` on ``date`` for infection histories and
      mobility susceptibility.
    - ``initialization`` uses ``daily_dates[:n_init]`` on ``initialization_date``
      for initialization infections.
    - ``rt_dates`` uses ``daily_dates[n_init:]`` on ``rt_date`` for daily log Rt,
      Rt, adjusted Rt, and subpopulation deviations.

    These mappings cover the described outputs of ``PopulationInfections``,
    ``SubpopulationInfections``, and ``MobilitySubpopulationInfections``. This
    function also adds ``MultiSignalModel``'s ``latent_infections`` and
    ``latent_infections_by_subpop`` on the full-history calendar. Those sites
    contain counts; the latent process's ``infections_aggregate`` contains
    per-capita infections. Internal states, innovations, reparameterized sites,
    and custom outputs without descriptions receive no coordinates here.

    A period output replaces the daily dimension with ``<site>_period_end`` and
    adds ``<site>_period_start`` as an auxiliary coordinate on that dimension.
    ``period_size`` and ``leading_days`` are already expressed in days by
    ``_period_outputs()``. The shared ``_temporal_period_calendar()`` calculation
    includes every period overlapping the selected range. Nominal boundaries
    can precede its first date or follow its endpoint. This differs from weekly
    count observations, which retain only complete reporting periods.

    The trailing dimension follows ``population_dimension``: None adds no axis,
    ``single_process`` adds an axis labeled ``(0,)``, and ``subpopulation`` adds
    the supplied ordered labels. Singleton axes are preserved. Event shapes
    come from coordinate lengths and exclude sample dimensions such as chain
    and draw. Coordinate values and auxiliary coordinates are immutable tuples.

    Fitting and output preparation call this function with their respective
    calendars. These records describe complete source arrays, including
    initialization; selecting a shorter exported date range belongs to result
    conversion.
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
