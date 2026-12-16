"""Assign calendar dates and population labels to supported model outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from pyrenew.modeldata.prepare import _Process, _Row

from pyrenew.latent.temporal_processes import _TemporalOutput
from pyrenew.time import _temporal_period_calendar

type _CoordinateValues = tuple[date | str | int, ...]


@dataclass(frozen=True)
class _ObservationMetadata:
    """Fitting flags and count availability on a site's source event shape.

    ``expected_indices=None`` uses the expected signal's entire grid; a tuple
    selects the positions corresponding to irregular observation rows.
    """

    used_in_likelihood: tuple[bool, ...]
    expected_site: str | None = None
    expected_indices: tuple[int, ...] | None = None
    available: tuple[bool, ...] = ()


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
    period_selection
        Whether export retains overlapping latent or complete observation periods.
    attributes
        Quantity descriptions and observation labels.
    observation
        Fitting participation and generated-count availability before date selection.
    """

    event_shape: tuple[int, ...]
    dimensions: tuple[str, ...]
    coordinates: tuple[_CoordinateValues, ...]
    auxiliary_coordinates: tuple[
        tuple[str, tuple[str, ...], _CoordinateValues], ...
    ] = ()
    period_selection: Literal["overlap", "complete"] | None = None
    attributes: tuple[tuple[str, str], ...] = ()
    observation: _ObservationMetadata | None = None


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
        _TemporalOutput(
            "latent_infections",
            "history",
            None,
            description="Aggregate infection count per day.",
        ),
        _TemporalOutput(
            "latent_infections_by_subpop",
            "history",
            "subpopulation",
            description="Infection count per day within each subpopulation.",
        ),
    )
    result: dict[str, _SiteCoordinates] = {}
    for output in (*outputs, *count_outputs):
        if output.time_range is None:
            result[output.site] = _SiteCoordinates(
                (), (), (), attributes=(("description", output.description),)
            )
            continue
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
            period_selection="overlap" if output.period_size is not None else None,
            attributes=(("description", output.description),),
        )
    return result


def _observation_coordinates(
    record: _Process,
    *,
    daily_dates: tuple[date, ...],
    rows: tuple[_Row, ...],
    subpopulation_labels: tuple[str | int, ...],
) -> dict[str, _SiteCoordinates]:
    """Describe dense signals and generated observations using prepared execution rows.

    Returns
    -------
    dict[str, _SiteCoordinates]
        Source coordinates and observation metadata for each recorded output.
    """
    from pyrenew.modeldata.prepare import _calendar_rows, _used_in_likelihood

    is_count = record.is_count
    aggregate = record.aggregate
    dimensions: tuple[str, ...] = ("date",) if aggregate else ("date", "subpopulation")
    coordinates: tuple[_CoordinateValues, ...] = (
        (daily_dates,) if aggregate else (daily_dates, subpopulation_labels)
    )
    daily = _SiteCoordinates(tuple(map(len, coordinates)), dimensions, coordinates)
    grid = daily
    if is_count and record.period_days > 1:
        n_periods = record.n_periods(len(daily_dates))
        periods = tuple(
            dict.fromkeys(
                (row.start, row.end)
                for row in _calendar_rows(record, daily_dates[0], n_periods)
            )
        )
        dimension = f"{record.name}_period_end"
        dimensions = (dimension,) + dimensions[1:]
        coordinates = (tuple(end for _, end in periods),) + coordinates[1:]
        grid = _SiteCoordinates(
            tuple(map(len, coordinates)),
            dimensions,
            coordinates,
            (
                (
                    f"{record.name}_period_start",
                    (dimension,),
                    tuple(start for start, _ in periods),
                ),
            ),
            period_selection="complete",
        )
    generated = grid
    if not record.regular:
        dimension = f"{record.name}_row"
        auxiliary: list[tuple[str, tuple[str, ...], _CoordinateValues]] = []
        if is_count:
            auxiliary.extend(
                (
                    (
                        f"{dimension}_period_start",
                        (dimension,),
                        tuple(row.start for row in rows),
                    ),
                    (
                        f"{dimension}_period_end",
                        (dimension,),
                        tuple(row.end for row in rows),
                    ),
                )
            )
        else:
            auxiliary.extend(
                (
                    (f"{dimension}_date", (dimension,), tuple(row.end for row in rows)),
                    (
                        f"{dimension}_sensor",
                        (dimension,),
                        tuple(row.sensor or "" for row in rows),
                    ),
                )
            )
        if not aggregate:
            auxiliary.append(
                (
                    f"{dimension}_subpopulation",
                    (dimension,),
                    tuple(
                        subpopulation_labels[row.population]
                        for row in rows
                        if row.population is not None
                    ),
                )
            )
        auxiliary.append(
            (
                f"{dimension}_source_row",
                (dimension,),
                tuple(row.source if row.source is not None else -1 for row in rows),
            )
        )
        generated = _SiteCoordinates(
            (len(rows),),
            (dimension,),
            (tuple(range(len(rows))),),
            tuple(auxiliary),
        )
    result = {
        record.sites["predicted"]: _observation_attributes(record, grid, "expected"),
        record.sites["obs"]: _observation_attributes(
            record, generated, "posterior_predictive"
        ),
    }
    if is_count:
        if record.period_days > 1:
            result[record.sites["predicted_daily"]] = _observation_attributes(
                record, daily, "expected"
            )
        if record.reporting_offset is not None:
            result[record.sites["prop_already_reported"]] = _SiteCoordinates(
                (len(daily_dates),),
                ("date",),
                (daily_dates,),
                attributes=(
                    (
                        "description",
                        "Fraction already reported by the fitting cutoff; dimensionless.",
                    ),
                ),
            )
    grid_used = _grid_likelihood_mask(record, grid)
    for site, coords in result.items():
        if dict(coords.attributes).get("quantity") == "expected":
            result[site] = replace(
                coords,
                observation=_ObservationMetadata(
                    grid_used
                    if coords.dimensions == grid.dimensions
                    else _grid_likelihood_mask(record, coords)
                ),
            )
    expected_site = record.sites["predicted"]
    generated_site = record.sites["obs"]
    regular = record.regular
    indices = None if regular else _row_grid_indices(rows, grid)
    used = (
        grid_used
        if regular
        else tuple(_used_in_likelihood(row, record) for row in rows)
    )
    available: tuple[bool, ...] = ()
    if is_count:
        first_available = daily_dates[0] + timedelta(days=record.lookback_days)
        starts = (
            grid.auxiliary_coordinates[0][2]
            if grid.period_selection
            else grid.coordinates[0]
        )
        daily_available = tuple(
            start >= first_available for start in cast(tuple[date, ...], starts)
        )
        width = 1 if aggregate else len(subpopulation_labels)
        grid_available = tuple(flag for flag in daily_available for _ in range(width))
        available = (
            grid_available
            if indices is None
            else tuple(grid_available[index] for index in indices)
        )
    result[generated_site] = replace(
        result[generated_site],
        observation=_ObservationMetadata(
            used,
            expected_site if is_count else None,
            indices if is_count else None,
            available,
        ),
    )
    return result


def _select_observation_rows(
    coordinates: _SiteCoordinates, indices: tuple[int, ...]
) -> _SiteCoordinates:
    """Select fitting rows from irregular count or measurement coordinates.

    Returns
    -------
    _SiteCoordinates
        Selected row labels and metadata, with consecutive row coordinates.
    """
    if len(indices) == coordinates.event_shape[0]:
        return coordinates
    metadata = coordinates.observation
    assert metadata is not None
    return replace(
        coordinates,
        event_shape=(len(indices),),
        coordinates=(tuple(range(len(indices))),),
        auxiliary_coordinates=tuple(
            (name, dims, tuple(values[i] for i in indices))
            for name, dims, values in coordinates.auxiliary_coordinates
        ),
        observation=replace(
            metadata,
            used_in_likelihood=tuple(metadata.used_in_likelihood[i] for i in indices),
            expected_indices=tuple(metadata.expected_indices[i] for i in indices)
            if metadata.expected_indices is not None
            else None,
            available=tuple(metadata.available[i] for i in indices)
            if metadata.available
            else (),
        ),
    )


def _row_grid_indices(
    rows: tuple[_Row, ...], grid: _SiteCoordinates
) -> tuple[int, ...]:
    """Locate each observation row in a flattened dense expected-signal grid.

    Returns
    -------
    tuple[int, ...]
        Flat positions in execution-row order.
    """
    positions = {day: i for i, day in enumerate(grid.coordinates[0])}
    width = grid.event_shape[1] if len(grid.event_shape) > 1 else 1
    return tuple(positions[row.end] * width + (row.population or 0) for row in rows)


def _grid_likelihood_mask(record: _Process, grid: _SiteCoordinates) -> tuple[bool, ...]:
    """Mark grid cells whose dates and populations contributed observations to fitting.

    Returns
    -------
    tuple[bool, ...]
        Fitting participation in flattened grid order.
    """
    from pyrenew.modeldata.prepare import _used_in_likelihood

    width = grid.event_shape[1] if len(grid.event_shape) > 1 else 1
    used = [False] * (grid.event_shape[0] * width)
    positions = {day: i for i, day in enumerate(grid.coordinates[0])}
    for row in record.rows:
        if not _used_in_likelihood(row, record):
            continue
        for offset in range((row.end - row.start).days + 1):
            i = positions.get(row.start + timedelta(days=offset))
            if i is not None:
                used[i * width + (row.population or 0)] = True
    return tuple(used)


def _observation_attributes(
    record: _Process, coordinates: _SiteCoordinates, quantity: str
) -> _SiteCoordinates:
    """Attach the observation name, kind, and quantity to a coordinate record.

    Returns
    -------
    _SiteCoordinates
        Coordinate record with observation attributes.
    """
    kind = "count" if record.is_count else "measurement"
    description = (
        "Conditional count mean on the reporting grid."
        if quantity == "expected" and kind == "count"
        else "Underlying measurement signal before noise and sensor offsets."
        if quantity == "expected"
        else f"Generated {kind} observations."
    )
    return replace(
        coordinates,
        attributes=(
            ("observation", record.name),
            ("quantity", quantity),
            ("observation_kind", kind),
            ("description", description),
        ),
    )
