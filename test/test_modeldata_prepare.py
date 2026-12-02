"""Dated fitting arrays checked against independently calculated positions."""

from datetime import date

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import polars as pl
import pytest

from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import PopulationInfections, RandomWalk, SubpopulationInfections
from pyrenew.model import MultiSignalModel, PyrenewBuilder
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from pyrenew.observation import (
    HierarchicalNormalNoise,
    MeasurementObservation,
    PoissonNoise,
    PopulationCounts,
    SubpopulationCounts,
)
from pyrenew.randomvariable import DistributionalVariable, VectorizedVariable


def make_model(
    *,
    subpop: bool = False,
    weekly: bool = False,
    irregular: bool = False,
    reporting: bool = False,
) -> MultiSignalModel:
    """Build a small model with three initialization days and one count process.

    Returns
    -------
    MultiSignalModel
        Builder-created model with a single count process.
    """
    builder = PyrenewBuilder()
    process = RandomWalk(innovation_sd_rv=DeterministicVariable("sd", 0.01))
    builder.configure_latent(
        SubpopulationInfections if subpop else PopulationInfections,
        gen_int_rv=DeterministicPMF("gi", jnp.array([0.2, 0.5, 0.3])),
        I0_rv=DeterministicVariable("initial", 0.001),
        log_rt_time_0_rv=DeterministicVariable("log_rt", 0.0),
        **(
            {"baseline_rt_process": process, "subpop_rt_deviation_process": process}
            if subpop
            else {"single_rt_process": process}
        ),
    )
    builder.add_observation(
        (SubpopulationCounts if subpop else PopulationCounts)(
            name="counts",
            ascertainment_rate_rv=DeterministicVariable("rate", 0.1),
            delay_distribution_rv=DeterministicPMF("delay", jnp.array([1.0])),
            noise=PoissonNoise(),
            aggregation="weekly" if weekly else "daily",
            start_dow=6,
            reporting_schedule="irregular" if irregular else "regular",
            right_truncation_rv=DeterministicPMF("reporting", jnp.array([0.5, 0.5]))
            if reporting
            else None,
        )
    )
    return builder.build()


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("weekly", [False, True])
def test_count_arrays(subpop: bool, irregular: bool, weekly: bool) -> None:
    """Dense and sparse arrays place observed and missing rows correctly."""
    model = make_model(subpop=subpop, weekly=weekly, irregular=irregular)
    populations = SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None
    days = ["2026-01-17", "2026-01-10"] if weekly else ["2026-01-06", "2026-01-04"]
    observations = ObservationData(
        days, [None, 7], subpopulations=["A", "B"] if subpop else None
    )
    data = prepare_model_data(
        model,
        {"counts": observations},
        subpopulations=populations,
    )
    args = data.model_kwargs["counts"]
    n = model.latent.n_initialization_points
    assert n == 3
    if irregular:
        np.testing.assert_array_equal(args["obs"], [7])
        np.testing.assert_array_equal(
            args["period_end_times"], [n + (6 if weekly else 0)]
        )
        if subpop:
            np.testing.assert_array_equal(args["subpop_indices"], [0])
        assert data.aligned_observations.height == 2
    else:
        expected = np.full(
            (2 if weekly else 6, 2) if subpop else (2 if weekly else 6,), np.nan
        )
        expected[(0 if weekly else 3, 0) if subpop else (0 if weekly else 3)] = 7
        np.testing.assert_array_equal(args["obs"], expected)
    assert data.aligned_observations["used_in_likelihood"].sum() == 1
    assert data.daily_dates[0] == date(2026, 1, 1)
    assert data.training_start == date(2026, 1, 4)
    assert data.training_end == date(2026, 1, 17 if weekly else 6)
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(population_size=10000, **data.model_kwargs)
    assert trace["counts_obs"]["is_observed"]
    observations.values = (999, 999)
    assert data._processes[0].rows[0].value == 7


def test_supplied_periods_duplicates_and_invalid_rows() -> None:
    """Include every supplied week, preserve source positions, and validate rows."""
    model = make_model(weekly=True)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-17", "2026-01-03", "2026-01-10"], [3, 1, 2]
            )
        },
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
            )


@pytest.mark.parametrize("irregular", [False, True])
def test_empty_and_reporting(irregular: bool) -> None:
    """An empty weekly process uses another signal's dates and its own cutoff."""
    model = make_model(weekly=True, irregular=irregular, reporting=True)
    daily = make_model().observations["counts"]
    daily.name = "daily"
    model.observations["daily"] = daily
    observations = {"daily": ObservationData(["2026-01-05"], [2])}
    with pytest.raises(ValueError, match="reporting_cutoff_date"):
        prepare_model_data(model, observations)
    supplied = ObservationData([], [], reporting_cutoff_date="2026-01-07")
    observations["counts"] = supplied
    data = prepare_model_data(model, observations)
    assert data.model_kwargs["counts"]["obs"].shape == (0,)
    assert data.model_kwargs["counts"]["right_truncation_offset"] == 2
    assert data.training_start == data.training_end == date(2026, 1, 5)
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(population_size=1000, **data.model_kwargs)
    for cutoff in ["invalid", "2026-01-04"]:
        supplied.reporting_cutoff_date = cutoff
        with pytest.raises(ValueError, match="reporting_cutoff_date"):
            prepare_model_data(model, observations)


@pytest.mark.parametrize(
    "observations",
    [
        {},
        {"counts": ObservationData([], [])},
        {"counts": ObservationData([], [], reporting_cutoff_date="2026-01-07")},
    ],
)
def test_no_dated_rows(observations: dict[str, ObservationData]) -> None:
    """Neither empty processes nor reporting metadata establish training coverage."""
    with pytest.raises(
        ValueError, match="dated observation row.*infer training bounds"
    ):
        prepare_model_data(make_model(reporting=True), observations)


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_all_missing_counts(weekly: bool, irregular: bool) -> None:
    """Missing-valued boundary rows define coverage without adding likelihood."""
    model = make_model(weekly=weekly, irregular=irregular)
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-17", "2026-01-10"], [None, np.nan])},
    )
    assert data.training_start == date(2026, 1, 4 if weekly else 10)
    assert data.training_end == date(2026, 1, 17)
    assert not data.aligned_observations["used_in_likelihood"].any()
    if irregular:
        assert data.model_kwargs["counts"]["obs"].shape == (0,)
    else:
        assert np.isnan(data.model_kwargs["counts"]["obs"]).all()
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(population_size=1000, **data.model_kwargs)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_window_and_partial_week_prediction(reverse: bool) -> None:
    """Different calendars share full fitting periods and forecast a partial last week."""
    model = make_model(weekly=True)
    monday = make_model(weekly=True).observations["counts"]
    monday.name = "monday"
    monday.start_dow = 0
    daily = make_model().observations["counts"]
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
    data = prepare_model_data(model, observations)
    assert data.training_start == date(2026, 1, 4)
    assert data.training_end == date(2026, 1, 14)
    assert data.daily_dates[0] == date(2026, 1, 1)
    assert data.model_kwargs["n_days_post_init"] == 11
    assert data.aligned_observations["used_in_likelihood"].sum() == 3
    np.testing.assert_array_equal(data.model_kwargs["counts"]["obs"], [3])
    np.testing.assert_array_equal(data.model_kwargs["monday"]["obs"], [4])
    request = data.for_prediction(end_date="2026-01-17")
    counts = request.output_rows.filter(
        (pl.col("observation") == "counts") & (pl.col("quantity") == "observed")
    )
    assert counts["period_start"].to_list() == [date(2026, 1, 4), date(2026, 1, 11)]
    assert counts["period_end"].to_list() == [date(2026, 1, 10), date(2026, 1, 17)]
    assert request.output_rows.filter(pl.col("observation") == "monday").height == 2
    model.validate_data(**request.model_kwargs)


def test_missing_boundary_values_preserve_coverage() -> None:
    """Masking endpoint values preserves the window while deleting their rows narrows it."""
    model = make_model()
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-03-31", "2026-02-01", "2026-01-01"], [None, 7, np.nan]
            )
        },
    )
    assert data.training_start == date(2026, 1, 1)
    assert data.training_end == date(2026, 3, 31)
    assert data.aligned_observations["used_in_likelihood"].sum() == 1
    filtered = prepare_model_data(
        model, {"counts": ObservationData(["2026-02-01"], [7])}
    )
    assert filtered.training_start == filtered.training_end == date(2026, 2, 1)


@pytest.mark.parametrize("x64,value", [(False, 2**24 + 1), (True, 2**53 + 1)])
def test_count_precision(x64: bool, value: int) -> None:
    """Reject integer rounding in both supported execution precisions."""
    with jax.enable_x64(x64):
        model = make_model()
        with pytest.raises(ValueError, match="row 0.*exactly"):
            prepare_model_data(
                model,
                {"counts": ObservationData(["2026-01-04"], [value])},
            )


def test_duplicate_after_population_resolution() -> None:
    """Omitted and explicit sole-population labels identify the same key."""
    with pytest.raises(ValueError, match="duplicate"):
        prepare_model_data(
            make_model(subpop=True),
            {
                "counts": ObservationData(
                    ["2026-01-04"] * 2, [1, None], subpopulations=[None, "A"]
                )
            },
            subpopulations=SubpopulationData([("A", 1.0)]),
        )


class ExampleMeasurement(MeasurementObservation):
    """A simple signed signal for checking measurement preparation."""

    def validate(self) -> None:
        """Validate the supplied noise and temporal distribution."""
        self.noise.validate()
        self._validate_pmf(self.temporal_pmf_rv(), "temporal_pmf_rv")

    def _predicted_obs(self, infections: jax.Array) -> jax.Array:
        """Return a daily signed signal before sensor effects.

        Returns
        -------
        jax.Array
            Daily underlying measurement signal by population.
        """
        return jnp.log(infections)


def measurement_model() -> MultiSignalModel:
    """Add a compatible measurement process to a two-population builder model.

    Returns
    -------
    MultiSignalModel
        Model containing count and measurement processes.
    """
    model = make_model(subpop=True)
    model.observations["measure"] = ExampleMeasurement(
        "measure",
        DeterministicPMF("temporal", jnp.array([1.0])),
        HierarchicalNormalNoise(
            sensor_mode_rv=VectorizedVariable(
                "modes", DistributionalVariable("mode", dist.Normal(0, 1))
            ),
            sensor_sd_rv=VectorizedVariable(
                "sds", DistributionalVariable("sd", dist.LogNormal(0, 1))
            ),
        ),
    )
    return model


def test_measurement_fitting() -> None:
    """All supplied sensors and dates are retained, including missing-only sensors."""
    model = measurement_model()
    supplied = ObservationData(
        ["2026-01-05", "2026-01-06", "2026-01-11", "2026-01-03"],
        [-0.8, -1.1, None, -0.9],
        subpopulations=["A", "B", "A", "B"],
        sensors=["Shared", "Shared", "New", "Early"],
    )
    data = prepare_model_data(
        model,
        {"measure": supplied},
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
        model.sample(population_size=1000, **data.model_kwargs)
    assert trace["measure_obs"]["value"].shape == (3,)
    assert (
        data.aligned_observations.filter(pl.col("observation") == "measure").height == 4
    )
    supplied.values = (None,) * 4
    empty = prepare_model_data(
        model,
        {"measure": supplied},
        subpopulations=data.subpopulations,
    )
    assert empty.model_kwargs["measure"]["obs"].shape == (0,)
    assert empty.model_kwargs["measure"]["n_sensors"] == 3
    assert empty.training_start == data.training_start
    assert empty.training_end == data.training_end
    with numpyro.handlers.seed(rng_seed=4):
        model.sample(population_size=1000, **empty.model_kwargs)


def test_measurement_errors() -> None:
    """Require sensor rows and finite execution values, including in float32."""
    model = measurement_model()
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
                subpopulations=populations,
            )
    with (
        jax.enable_x64(False),
        pytest.raises(ValueError, match="measure.*row 0.*finite"),
    ):
        prepare_model_data(
            model,
            {"measure": ObservationData(["2026-01-04"], [1e100], sensors=["S"])},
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
    start: str, end: str, week_start: int, dates: list[str]
) -> None:
    """Weekly placement remains correct across leap days and year boundaries."""
    model = make_model(weekly=True)
    model.observations["counts"].start_dow = week_start
    prepared = prepare_model_data(
        model,
        {"counts": ObservationData(dates, [3, 4])},
    )
    assert prepared.training_start == date.fromisoformat(start)
    assert prepared.training_end == date.fromisoformat(end)
    np.testing.assert_array_equal(prepared.model_kwargs["counts"]["obs"], [3, 4])
    request = prepared.for_prediction(end_date=end)
    assert request.output_rows["period_end"].to_list() == [
        date.fromisoformat(day) for day in dates for _ in range(2)
    ]


def test_measurement_duplicates_and_required_labels() -> None:
    """Check sensor and population keys on all supplied rows."""
    model = measurement_model()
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
                subpopulations=populations,
            )


def test_dense_likelihood_mask() -> None:
    """Only supplied finite values contribute likelihood despite generated grid cells."""
    model = make_model()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-04", "2026-01-05"], [0, None])},
    )
    with numpyro.handlers.seed(rng_seed=5), numpyro.handlers.trace() as trace:
        model.sample(population_size=1000, **data.model_kwargs)
    site = trace["counts_obs"]
    likelihood = np.asarray(site["fn"].log_prob(site["value"]))
    assert likelihood[3] < 0
    np.testing.assert_array_equal(likelihood[[0, 1, 2, 4]], 0)


def test_unknown_process_and_unneeded_cutoff() -> None:
    """Reject keys absent from the model and cutoffs without reporting adjustment."""
    model = make_model()
    with pytest.raises(ValueError, match="Unknown observation"):
        prepare_model_data(
            model,
            {"absent": ObservationData([], [])},
        )
    with pytest.raises(ValueError, match="requires reporting adjustment"):
        prepare_model_data(
            model,
            {
                "counts": ObservationData(
                    ["2026-01-04"], [1], reporting_cutoff_date="2026-01-05"
                )
            },
        )


def test_invalid_preparation_input_types() -> None:
    """Require a model, an observation mapping, and the documented data objects."""
    model = make_model()
    observations = {"counts": ObservationData(["2026-01-04"], [1])}
    with pytest.raises(TypeError, match="Expected a MultiSignalModel"):
        prepare_model_data(None, observations)
    with pytest.raises(TypeError, match="observation mapping"):
        prepare_model_data(model, [])
    with pytest.raises(TypeError, match="subpopulations must be SubpopulationData"):
        prepare_model_data(model, observations, subpopulations=[("A", 1.0)])
    with pytest.raises(
        TypeError, match="Observation 'counts': expected ObservationData"
    ):
        prepare_model_data(model, {"counts": [1]})


def test_incompatible_population_descriptions() -> None:
    """Require a partition for subpopulation models and one entry for population models."""
    observations = {"counts": ObservationData(["2026-01-04"], [1])}
    with pytest.raises(
        ValueError, match="Subpopulation latent models require SubpopulationData"
    ):
        prepare_model_data(make_model(subpop=True), observations)
    with pytest.raises(
        ValueError, match="PopulationInfections requires one subpopulation"
    ):
        prepare_model_data(
            make_model(),
            observations,
            subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
        )


def test_unsupported_observation_process() -> None:
    """Identify processes that cannot be prepared as counts or measurements."""
    model = make_model()
    model.observations["unsupported"] = object()
    with pytest.raises(
        NotImplementedError,
        match="Observation 'unsupported': unsupported observation process",
    ):
        prepare_model_data(model, {"counts": ObservationData(["2026-01-04"], [1])})


@pytest.mark.parametrize("subpop", [False, True])
def test_population_counts_reject_subpopulation_labels(subpop: bool) -> None:
    """Whole-population counts cannot select a constituent population by label."""
    model = make_model(subpop=subpop)
    model.observations["counts"] = make_model().observations["counts"]
    with pytest.raises(
        ValueError, match="counts.*row 0: subpopulation label must be null"
    ):
        prepare_model_data(
            model,
            {"counts": ObservationData(["2026-01-04"], [1], subpopulations=["A"])},
            subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)])
            if subpop
            else None,
        )


def test_counts_reject_sensor_labels() -> None:
    """Count observations reject sensor labels even when their values are missing."""
    with pytest.raises(
        ValueError, match="counts.*row 0: counts require null sensor labels"
    ):
        prepare_model_data(
            make_model(),
            {"counts": ObservationData(["2026-01-04"], [None], sensors=["S"])},
        )


@pytest.mark.parametrize("x64", [False, True])
def test_count_overflow(x64: bool) -> None:
    """Report integers too large for floating-point conversion with row context."""
    with (
        jax.enable_x64(x64),
        pytest.raises(ValueError, match="counts.*row 0: value cannot be represented"),
    ):
        prepare_model_data(
            make_model(), {"counts": ObservationData(["2026-01-04"], [10**1000])}
        )


@pytest.mark.parametrize(
    "cutoff,error,message",
    [(123, TypeError, "unsupported date"), ("2026-02-30", ValueError, "invalid date")],
)
def test_invalid_assigned_reporting_cutoff(
    cutoff: object, error: type[Exception], message: str
) -> None:
    """Revalidate assigned cutoff dates and identify their process and field."""
    supplied = ObservationData(["2026-01-04"], [1])
    supplied.reporting_cutoff_date = cutoff
    with pytest.raises(error, match=f"counts.*reporting_cutoff_date: {message}"):
        prepare_model_data(make_model(reporting=True), {"counts": supplied})
