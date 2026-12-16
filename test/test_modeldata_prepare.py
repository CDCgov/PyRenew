"""Dated fitting arrays checked against independently calculated positions."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date

import jax
import numpy as np
import numpyro
import polars as pl
import pytest
from numpy import nan

from pyrenew.deterministic import DeterministicVariable
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from test.test_helpers import count_process


@pytest.mark.parametrize("population_size", [1, 10000, 1000.0, 1234.5])
def test_population_size_retained(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    population_size: float,
) -> None:
    """Retain positive population sizes without changing their value or type."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=population_size,
    )
    assert data.population_size == population_size
    assert type(data.population_size) is type(population_size)
    assert data.model_kwargs["population_size"] == population_size
    assert type(data.model_kwargs["population_size"]) is type(population_size)


@pytest.mark.parametrize("population_size", [0, -1, -0.5, np.nan, np.inf, -np.inf])
def test_invalid_population_size(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    population_size: float,
) -> None:
    """Reject nonpositive and nonfinite population sizes during preparation."""
    with pytest.raises(
        ValueError, match="population_size must be finite and greater than zero"
    ):
        prepare_model_data(
            modeldata_model_factory(),
            {"counts": ObservationData(["2026-01-04"], [1])},
            population_size=population_size,
        )


@pytest.mark.parametrize(
    "subpop,irregular,weekly,obs,times,populations",
    [
        (False, False, False, [nan, nan, nan, 7, nan, nan], None, None),
        (False, False, True, [7, nan], None, None),
        (False, True, False, [7], [3], None),
        (False, True, True, [7], [9], None),
        (
            True,
            False,
            False,
            [[nan, nan], [nan, nan], [nan, nan], [7, nan], [nan, nan], [nan, nan]],
            None,
            [0, 1],
        ),
        (True, False, True, [[7, nan], [nan, nan]], None, [0, 1]),
        (True, True, False, [7], [3], [0]),
        (True, True, True, [7], [9], [0]),
    ],
    ids=[
        "population-daily",
        "population-weekly",
        "population-sparse-daily",
        "population-sparse-weekly",
        "subpopulation-daily",
        "subpopulation-weekly",
        "subpopulation-sparse-daily",
        "subpopulation-sparse-weekly",
    ],
)
def test_count_arrays(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
    weekly: bool,
    obs: list[float] | list[list[float]],
    times: list[int] | None,
    populations: list[int] | None,
) -> None:
    """Place observed and missing rows on each dense or sparse count grid."""
    days = ["2026-01-17", "2026-01-10"] if weekly else ["2026-01-06", "2026-01-04"]
    data = prepare_model_data(
        modeldata_model_factory(subpop=subpop, weekly=weekly, irregular=irregular),
        {
            "counts": ObservationData(
                days, [None, 7], subpopulations=["A", "B"] if subpop else None
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    args = data.model_kwargs["counts"]
    np.testing.assert_array_equal(args["obs"], obs)
    np.testing.assert_array_equal(args.get("period_end_times"), times)
    np.testing.assert_array_equal(args.get("subpop_indices"), populations)
    assert data.aligned_observations.height == (2 if irregular else np.size(obs))
    assert data.aligned_observations["used_in_likelihood"].sum() == 1
    assert data.daily_dates[0] == date(2026, 1, 1)
    assert data.training_start == date(2026, 1, 4)
    assert data.training_end == date(2026, 1, 17 if weekly else 6)


@pytest.mark.parametrize(
    "subpop,weekly,irregular", [(False, False, False), (True, True, True)]
)
def test_count_execution(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    weekly: bool,
    irregular: bool,
) -> None:
    """Prepared dense population and sparse subpopulation counts condition the model."""
    model = modeldata_model_factory(subpop=subpop, weekly=weekly, irregular=irregular)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10"], [7], subpopulations=["B"] if subpop else None
            )
        },
        population_size=10000,
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(**data.model_kwargs)
    assert trace["counts_obs"]["is_observed"]


def test_supplied_periods_duplicates_and_invalid_rows(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Include every supplied week, preserve source positions, and validate rows."""
    model = modeldata_model_factory(weekly=True)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-17", "2026-01-03", "2026-01-10"], [3, 1, 2]
            )
        },
        population_size=1000,
    )
    assert data.training_start == date(2025, 12, 28)
    assert data.training_end == date(2026, 1, 17)
    assert data.aligned_observations["source_row"].to_list() == [1, 2, 0]
    assert data.aligned_observations["used_in_likelihood"].sum() == 3
    np.testing.assert_array_equal(data.model_kwargs["counts"]["obs"], [1, 2, 3])
    for dates, values in [
        (["2026-01-03"] * 2, [1, 1]),
        (["2026-01-02"], [1]),
        (["2026-01-03"], [-1]),
    ]:
        with pytest.raises(ValueError, match="counts.*row"):
            prepare_model_data(
                model,
                {"counts": ObservationData(dates, values)},
                population_size=1000,
            )


@pytest.mark.parametrize("irregular", [False, True])
def test_empty_and_reporting(
    modeldata_model_factory: Callable[..., MultiSignalModel], irregular: bool
) -> None:
    """An empty weekly process uses another signal's dates and its own cutoff."""
    model = modeldata_model_factory(weekly=True, irregular=irregular, reporting=True)
    daily = modeldata_model_factory().observations["counts"]
    daily.name = "daily"
    model.observations["daily"] = daily
    observations = {"daily": ObservationData(["2026-01-05"], [2])}
    with pytest.raises(ValueError, match="reporting_cutoff_date"):
        prepare_model_data(model, observations, population_size=1000)
    supplied = ObservationData([], [], reporting_cutoff_date="2026-01-07")
    observations["counts"] = supplied
    data = prepare_model_data(model, observations, population_size=1000)
    assert data.model_kwargs["counts"]["obs"].shape == (0,)
    assert data.model_kwargs["counts"]["right_truncation_offset"] == 2
    assert data.training_start == data.training_end == date(2026, 1, 5)
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(**data.model_kwargs)
    observations["counts"] = replace(supplied, reporting_cutoff_date="2026-01-04")
    data = prepare_model_data(model, observations, population_size=1000)
    assert data.model_kwargs["counts"]["right_truncation_offset"] == -1
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(**data.model_kwargs)


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_signals_with_different_reporting_cutoffs(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
) -> None:
    """Anchor each signal's reporting fractions to its cutoff on the shared axis."""
    model = modeldata_model_factory(subpop=subpop, irregular=irregular, reporting=True)
    model.observations["later"] = count_process(
        "later",
        DeterministicVariable("later_rate", 0.1),
        subpop=subpop,
        aggregation="daily",
        irregular=irregular,
        reporting=[0.5, 0.5],
    )
    labels = ["A", "B"] if subpop else None
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-04", "2026-01-05", "2026-01-07"],
                [1, 2, 0],
                subpopulations=["A", "B", "A"] if subpop else None,
                reporting_cutoff_date="2026-01-05",
            ),
            "later": ObservationData(
                ["2026-01-06", "2026-01-07"],
                [3, 4],
                subpopulations=labels,
                reporting_cutoff_date="2026-01-08",
            ),
        },
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)]) if subpop else None,
    )
    assert data.training_end == date(2026, 1, 7)
    assert data.model_kwargs["counts"]["right_truncation_offset"] == -2
    assert data.model_kwargs["later"]["right_truncation_offset"] == 1
    supplied = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert supplied.filter(pl.col("observation") == "counts")[
        "used_in_likelihood"
    ].to_list() == [True, True, False]
    assert supplied.filter(pl.col("observation") == "later")[
        "used_in_likelihood"
    ].to_list() == [True, True]
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(**data.model_kwargs)
    np.testing.assert_array_equal(
        trace["counts_prop_already_reported"]["value"],
        [1, 1, 1, 1, 0.5, 0, 0],
    )
    np.testing.assert_array_equal(
        trace["later_prop_already_reported"]["value"], np.ones(7)
    )
    assert trace["counts_obs"]["is_observed"]
    assert trace["later_obs"]["is_observed"]


@pytest.mark.parametrize(
    "observations",
    [
        {},
        {"counts": ObservationData([], [])},
        {"counts": ObservationData([], [], reporting_cutoff_date="2026-01-07")},
    ],
)
def test_no_dated_rows(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    observations: dict[str, ObservationData],
) -> None:
    """Neither empty processes nor reporting metadata establish training coverage."""
    with pytest.raises(
        ValueError, match="dated observation row.*infer training bounds"
    ):
        prepare_model_data(
            modeldata_model_factory(reporting=True), observations, population_size=1000
        )


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_all_missing_counts(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    weekly: bool,
    irregular: bool,
) -> None:
    """Missing-valued boundary rows define coverage without adding likelihood."""
    model = modeldata_model_factory(weekly=weekly, irregular=irregular)
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-17", "2026-01-10"], [None, np.nan])},
        population_size=1000,
    )
    assert data.training_start == date(2026, 1, 4 if weekly else 10)
    assert data.training_end == date(2026, 1, 17)
    assert not data.aligned_observations["used_in_likelihood"].any()
    if irregular:
        assert data.model_kwargs["counts"]["obs"].shape == (0,)
    else:
        assert np.isnan(data.model_kwargs["counts"]["obs"]).all()
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(**data.model_kwargs)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_window_and_partial_week_prediction(
    modeldata_model_factory: Callable[..., MultiSignalModel], reverse: bool
) -> None:
    """Different calendars share full fitting periods and forecast a partial last week."""
    model = modeldata_model_factory(weekly=True)
    monday = modeldata_model_factory(weekly=True).observations["counts"]
    monday.name = "monday"
    monday.start_dow = 0
    daily = modeldata_model_factory().observations["counts"]
    daily.name = "daily"
    model.observations.update({"monday": monday, "daily": daily})
    observations = {
        "counts": ObservationData(["2026-01-10"], [3]),
        "monday": ObservationData(["2026-01-11"], [4]),
        "daily": ObservationData(["2026-01-14", "2026-01-06"], [None, 5]),
    }
    if reverse:
        model.observations = dict(reversed(list(model.observations.items())))
        observations = dict(reversed(list(observations.items())))
    data = prepare_model_data(model, observations, population_size=1000)
    assert data.training_start == date(2026, 1, 4)
    assert data.training_end == date(2026, 1, 14)
    assert data.daily_dates[0] == date(2026, 1, 1)
    assert data.model_kwargs["n_days_post_init"] == 11
    assert data.aligned_observations["used_in_likelihood"].sum() == 3
    np.testing.assert_array_equal(data.model_kwargs["counts"]["obs"], [3])
    np.testing.assert_array_equal(data.model_kwargs["monday"]["obs"], [4])
    request = data.prepare_prediction(end_date="2026-01-17")
    counts = request.output_rows.filter(
        (pl.col("observation") == "counts")
        & (pl.col("quantity") == "posterior_predictive")
    )
    assert counts["period_start"].to_list() == [date(2026, 1, 4), date(2026, 1, 11)]
    assert counts["period_end"].to_list() == [date(2026, 1, 10), date(2026, 1, 17)]
    assert request.output_rows.filter(pl.col("observation") == "monday").height == 2
    validation_kwargs = request.model_kwargs
    validation_kwargs.pop("population_size")
    model.validate_data(**validation_kwargs)


def test_missing_boundary_values_preserve_coverage(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Masking endpoint values preserves the window while deleting their rows narrows it."""
    model = modeldata_model_factory()
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-03-31", "2026-02-01", "2026-01-01"], [None, 7, np.nan]
            )
        },
        population_size=1000,
    )
    assert data.training_start == date(2026, 1, 1)
    assert data.training_end == date(2026, 3, 31)
    assert data.aligned_observations["used_in_likelihood"].sum() == 1
    filtered = prepare_model_data(
        model, {"counts": ObservationData(["2026-02-01"], [7])}, population_size=1000
    )
    assert filtered.training_start == filtered.training_end == date(2026, 2, 1)


@pytest.mark.parametrize("x64,value", [(False, 2**24 + 1), (True, 2**53 + 1)])
def test_count_precision(
    modeldata_model_factory: Callable[..., MultiSignalModel], x64: bool, value: int
) -> None:
    """Reject integer rounding in both supported execution precisions."""
    with jax.enable_x64(x64):
        model = modeldata_model_factory()
        with pytest.raises(ValueError, match="row 0.*exactly"):
            prepare_model_data(
                model,
                {"counts": ObservationData(["2026-01-04"], [value])},
                population_size=1000,
            )


def test_duplicate_after_population_resolution(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Omitted and explicit sole-population labels identify the same key."""
    with pytest.raises(ValueError, match="duplicate"):
        prepare_model_data(
            modeldata_model_factory(subpop=True),
            {
                "counts": ObservationData(
                    ["2026-01-04"] * 2, [1, None], subpopulations=[None, "A"]
                )
            },
            population_size=1000,
            subpopulations=SubpopulationData([("A", 1.0)]),
        )


def test_measurement_fitting(modeldata_measurement_model: MultiSignalModel) -> None:
    """All supplied sensors and dates are retained, including missing-only sensors."""
    model = modeldata_measurement_model
    supplied = ObservationData(
        ["2026-01-05", "2026-01-06", "2026-01-11", "2026-01-03"],
        [-0.8, -1.1, None, -0.9],
        subpopulations=["A", "B", "A", "B"],
        sensors=["Shared", "Shared", "New", "Early"],
    )
    data = prepare_model_data(
        model,
        {"measure": supplied},
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    args = data.model_kwargs["measure"]
    assert data.training_start == date(2026, 1, 3)
    assert data.training_end == date(2026, 1, 11)
    assert data.sensor_labels["measure"] == ("Early", "New", "Shared")
    np.testing.assert_array_equal(args["times"], [3, 5, 6])
    np.testing.assert_array_equal(args["subpop_indices"], [1, 0, 1])
    np.testing.assert_array_equal(args["sensor_indices"], [0, 2, 2])
    np.testing.assert_allclose(args["obs"], [-0.9, -0.8, -1.1])
    with numpyro.handlers.seed(rng_seed=4), numpyro.handlers.trace() as trace:
        model.sample(**data.model_kwargs)
    assert trace["measure_obs"]["value"].shape == (3,)
    assert (
        data.aligned_observations.filter(pl.col("observation") == "measure").height == 4
    )
    supplied = replace(supplied, values=(None,) * 4)
    empty = prepare_model_data(
        model,
        {"measure": supplied},
        population_size=1000,
        subpopulations=data.subpopulations,
    )
    assert empty.model_kwargs["measure"]["obs"].shape == (0,)
    assert empty.model_kwargs["measure"]["n_sensors"] == 3
    assert empty.training_start == data.training_start
    assert empty.training_end == data.training_end
    with numpyro.handlers.seed(rng_seed=4):
        model.sample(**empty.model_kwargs)


def test_measurement_errors(modeldata_measurement_model: MultiSignalModel) -> None:
    """Require sensor rows and finite execution values, including in float32."""
    model = modeldata_measurement_model
    populations = SubpopulationData([("A", 1.0)])
    for measurements in [
        {},
        {"measure": ObservationData([], [])},
    ]:
        observations = {"counts": ObservationData(["2026-01-04"], [1]), **measurements}
        with pytest.raises(ValueError, match="supplied row"):
            prepare_model_data(
                model,
                observations,
                population_size=1000,
                subpopulations=populations,
            )
    with (
        jax.enable_x64(False),
        pytest.raises(ValueError, match="measure.*row 0.*finite"),
    ):
        prepare_model_data(
            model,
            {"measure": ObservationData(["2026-01-04"], [1e100], sensors=["S"])},
            population_size=1000,
            subpopulations=populations,
        )


@pytest.mark.parametrize(
    "start,end,week_start,dates",
    [
        ("2024-02-26", "2024-03-10", 0, ["2024-03-03", "2024-03-10"]),
        ("2025-12-28", "2026-01-10", 6, ["2026-01-03", "2026-01-10"]),
    ],
)
def test_weekly_calendar_boundaries(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    start: str,
    end: str,
    week_start: int,
    dates: list[str],
) -> None:
    """Weekly placement remains correct across leap days and year boundaries."""
    model = modeldata_model_factory(weekly=True)
    model.observations["counts"].start_dow = week_start
    prepared = prepare_model_data(
        model,
        {"counts": ObservationData(dates, [3, 4])},
        population_size=1000,
    )
    assert prepared.training_start == date.fromisoformat(start)
    assert prepared.training_end == date.fromisoformat(end)
    np.testing.assert_array_equal(prepared.model_kwargs["counts"]["obs"], [3, 4])
    request = prepared.prepare_prediction(end_date=end)
    assert request.output_rows["period_end"].to_list() == [
        date.fromisoformat(day) for day in dates for _ in range(2)
    ]


def test_measurement_duplicates_and_required_labels(
    modeldata_measurement_model: MultiSignalModel,
) -> None:
    """Check sensor and population keys on all supplied rows."""
    model = modeldata_measurement_model
    populations = SubpopulationData([("A", 0.4), ("B", 0.6)])
    for supplied, message in [
        (
            ObservationData(
                ["2026-01-03"] * 2,
                [None, None],
                subpopulations=["A", "A"],
                sensors=["S", "S"],
            ),
            "duplicate",
        ),
        (
            ObservationData(["2026-01-03"], [None], subpopulations=["A"]),
            "sensor labels",
        ),
        (
            ObservationData(
                ["2026-01-03"], [None], subpopulations=["Unknown"], sensors=["S"]
            ),
            "subpopulation",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare_model_data(
                model,
                {"measure": supplied},
                population_size=1000,
                subpopulations=populations,
            )


def test_dense_likelihood_mask(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Only supplied finite values contribute likelihood despite generated grid cells."""
    model = modeldata_model_factory()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-04", "2026-01-05"], [0, None])},
        population_size=1000,
    )
    with numpyro.handlers.seed(rng_seed=5), numpyro.handlers.trace() as trace:
        model.sample(**data.model_kwargs)
    site = trace["counts_obs"]
    likelihood = np.asarray(site["fn"].log_prob(site["value"]))
    assert likelihood[3] < 0
    np.testing.assert_array_equal(likelihood[[0, 1, 2, 4]], 0)


def test_unknown_process_and_unneeded_cutoff(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Reject keys absent from the model and cutoffs without reporting adjustment."""
    model = modeldata_model_factory()
    with pytest.raises(ValueError, match="Unknown observation"):
        prepare_model_data(
            model,
            {"absent": ObservationData([], [])},
            population_size=1000,
        )
    with pytest.raises(ValueError, match="requires reporting adjustment"):
        prepare_model_data(
            model,
            {
                "counts": ObservationData(
                    ["2026-01-04"], [1], reporting_cutoff_date="2026-01-05"
                )
            },
            population_size=1000,
        )


def test_invalid_preparation_input_types(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Require a model, an observation mapping, and the documented data objects."""
    model = modeldata_model_factory()
    observations = {"counts": ObservationData(["2026-01-04"], [1])}
    with pytest.raises(TypeError, match="Expected a MultiSignalModel"):
        prepare_model_data(None, observations, population_size=1000)
    with pytest.raises(TypeError, match="observation mapping"):
        prepare_model_data(model, [], population_size=1000)
    with pytest.raises(TypeError, match="subpopulations must be SubpopulationData"):
        prepare_model_data(
            model, observations, population_size=1000, subpopulations=[("A", 1.0)]
        )
    with pytest.raises(
        TypeError, match="Observation 'counts': expected ObservationData"
    ):
        prepare_model_data(model, {"counts": [1]}, population_size=1000)


def test_incompatible_population_descriptions(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Require a partition for subpopulation models and one entry for population models."""
    observations = {"counts": ObservationData(["2026-01-04"], [1])}
    with pytest.raises(
        ValueError, match="Subpopulation latent models require SubpopulationData"
    ):
        prepare_model_data(
            modeldata_model_factory(subpop=True), observations, population_size=1000
        )
    with pytest.raises(
        ValueError, match="PopulationInfections requires one subpopulation"
    ):
        prepare_model_data(
            modeldata_model_factory(),
            observations,
            population_size=1000,
            subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
        )


def test_unsupported_observation_process(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Identify processes that cannot be prepared as counts or measurements."""
    model = modeldata_model_factory()
    model.observations["unsupported"] = object()
    with pytest.raises(
        NotImplementedError,
        match="Observation 'unsupported': unsupported observation process",
    ):
        prepare_model_data(
            model,
            {"counts": ObservationData(["2026-01-04"], [1])},
            population_size=1000,
        )


@pytest.mark.parametrize("subpop", [False, True])
def test_population_counts_reject_subpopulation_labels(
    modeldata_model_factory: Callable[..., MultiSignalModel], subpop: bool
) -> None:
    """Whole-population counts cannot select a constituent population by label."""
    model = modeldata_model_factory(subpop=subpop)
    model.observations["counts"] = modeldata_model_factory().observations["counts"]
    with pytest.raises(
        ValueError, match="counts.*row 0: subpopulation label must be null"
    ):
        prepare_model_data(
            model,
            {"counts": ObservationData(["2026-01-04"], [1], subpopulations=["A"])},
            population_size=1000,
            subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)])
            if subpop
            else None,
        )


def test_counts_reject_sensor_labels(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Count observations reject sensor labels even when their values are missing."""
    with pytest.raises(
        ValueError, match="counts.*row 0: counts require null sensor labels"
    ):
        prepare_model_data(
            modeldata_model_factory(),
            {"counts": ObservationData(["2026-01-04"], [None], sensors=["S"])},
            population_size=1000,
        )


@pytest.mark.parametrize("x64", [False, True])
def test_count_overflow(
    modeldata_model_factory: Callable[..., MultiSignalModel], x64: bool
) -> None:
    """Report integers too large for floating-point conversion with row context."""
    with (
        jax.enable_x64(x64),
        pytest.raises(ValueError, match="counts.*row 0: value cannot be represented"),
    ):
        prepare_model_data(
            modeldata_model_factory(),
            {"counts": ObservationData(["2026-01-04"], [10**1000])},
            population_size=1000,
        )
