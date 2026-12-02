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
        training_start="2026-01-04",
        training_end="2026-01-17",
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
            (2 if weekly else 17, 2) if subpop else (2 if weekly else 17,), np.nan
        )
        expected[(0 if weekly else 3, 0) if subpop else (0 if weekly else 3)] = 7
        np.testing.assert_array_equal(args["obs"], expected)
    assert data.aligned_observations["used_in_likelihood"].sum() == 1
    assert data.daily_dates[0] == date(2026, 1, 1)
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(population_size=10000, **data.model_kwargs)
    assert trace["counts_obs"]["is_observed"]
    observations.values = (999, 999)
    assert data._processes[0].rows[0].value == 7


def test_exclusions_duplicates_and_invalid_rows() -> None:
    """Check all rows before date exclusions and preserve source positions."""
    model = make_model(weekly=True)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-03", "2026-01-10", "2026-01-17"], [1, 2, 3]
            )
        },
        training_start="2026-01-06",
        training_end="2026-01-14",
    )
    assert data.excluded_observations["reason"].to_list() == [
        "outside_training_window",
        "incomplete_count_period",
        "outside_training_window",
    ]
    assert data.excluded_observations["source_row"].to_list() == [0, 1, 2]
    assert data.aligned_observations["used_in_likelihood"].sum() == 0
    for dates, values in [
        (["2026-01-03"] * 2, [1, 1]),
        (["2026-01-02"], [1]),
        (["2026-01-03"], [-1]),
    ]:
        with pytest.raises(ValueError, match="counts.*row"):
            prepare_model_data(
                model,
                {"counts": ObservationData(dates, values)},
                training_start="2026-01-06",
                training_end="2026-01-14",
            )


@pytest.mark.parametrize("irregular", [False, True])
def test_empty_and_reporting(irregular: bool) -> None:
    """Unobserved processes have valid arrays, including zero weekly periods."""
    model = make_model(weekly=True, irregular=irregular, reporting=True)
    with pytest.raises(ValueError, match="reporting_cutoff_date"):
        prepare_model_data(
            model, {}, training_start="2026-01-05", training_end="2026-01-05"
        )
    supplied = ObservationData([], [], reporting_cutoff_date="2026-01-07")
    data = prepare_model_data(
        model,
        {"counts": supplied},
        training_start="2026-01-05",
        training_end="2026-01-05",
    )
    assert data.model_kwargs["counts"]["obs"].shape == (0,)
    assert data.model_kwargs["counts"]["right_truncation_offset"] == 2
    assert data.excluded_observations.schema["source_row"] == pl.Int64
    with numpyro.handlers.seed(rng_seed=1):
        model.sample(population_size=1000, **data.model_kwargs)
    supplied.reporting_cutoff_date = "invalid"
    with pytest.raises(ValueError, match="reporting_cutoff_date"):
        prepare_model_data(
            model,
            {"counts": supplied},
            training_start="2026-01-05",
            training_end="2026-01-05",
        )


@pytest.mark.parametrize("x64,value", [(False, 2**24 + 1), (True, 2**53 + 1)])
def test_count_precision(x64: bool, value: int) -> None:
    """Reject integer rounding in both supported execution precisions."""
    with jax.enable_x64(x64):
        model = make_model()
        with pytest.raises(ValueError, match="row 0.*exactly"):
            prepare_model_data(
                model,
                {"counts": ObservationData(["2026-01-04"], [value])},
                training_start="2026-01-04",
                training_end="2026-01-05",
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
            training_start="2026-01-04",
            training_end="2026-01-05",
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
    """Missing-only and shared sensors retain fixed indices; excluded sensors do not."""
    model = measurement_model()
    supplied = ObservationData(
        ["2026-01-05", "2026-01-06", "2026-01-11", "2026-01-03"],
        [-0.8, -1.1, None, -0.9],
        subpopulations=["A", "B", "A", "B"],
        sensors=["Shared", "Shared", "New", "Outside"],
    )
    data = prepare_model_data(
        model,
        {"measure": supplied},
        training_start="2026-01-04",
        training_end="2026-01-17",
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    args = data.model_kwargs["measure"]
    assert data.sensor_labels["measure"] == ("New", "Shared")
    np.testing.assert_array_equal(args["times"], [4, 5])
    np.testing.assert_array_equal(args["subpop_indices"], [0, 1])
    np.testing.assert_array_equal(args["sensor_indices"], [1, 1])
    np.testing.assert_allclose(args["obs"], [-0.8, -1.1])
    with numpyro.handlers.seed(rng_seed=4), numpyro.handlers.trace() as trace:
        model.sample(population_size=1000, **data.model_kwargs)
    assert trace["measure_obs"]["value"].shape == (2,)
    assert (
        data.aligned_observations.filter(pl.col("observation") == "measure").height == 3
    )
    supplied.values = (None,) * 4
    empty = prepare_model_data(
        model,
        {"measure": supplied},
        training_start="2026-01-04",
        training_end="2026-01-17",
        subpopulations=data.subpopulations,
    )
    assert empty.model_kwargs["measure"]["obs"].shape == (0,)
    assert empty.model_kwargs["measure"]["n_sensors"] == 2
    with numpyro.handlers.seed(rng_seed=4):
        model.sample(population_size=1000, **empty.model_kwargs)


def test_measurement_errors() -> None:
    """Require retained labels and finite execution values, including in float32."""
    model = measurement_model()
    populations = SubpopulationData([("A", 1.0)])
    for observations in [
        {},
        {"measure": ObservationData(["2026-01-03"], [None], sensors=["S"])},
    ]:
        with pytest.raises(ValueError, match="retained row"):
            prepare_model_data(
                model,
                observations,
                training_start="2026-01-04",
                training_end="2026-01-17",
                subpopulations=populations,
            )
    with (
        jax.enable_x64(False),
        pytest.raises(ValueError, match="measure.*row 0.*finite"),
    ):
        prepare_model_data(
            model,
            {"measure": ObservationData(["2026-01-04"], [1e100], sensors=["S"])},
            training_start="2026-01-04",
            training_end="2026-01-17",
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
        training_start=start,
        training_end=end,
    )
    np.testing.assert_array_equal(prepared.model_kwargs["counts"]["obs"], [3, 4])
    request = prepared.for_prediction(end_date=end)
    assert request.output_rows["period_end"].to_list() == [
        date.fromisoformat(day) for day in dates for _ in range(2)
    ]


def test_measurement_duplicates_and_required_labels() -> None:
    """Check sensor and population keys before excluding out-of-window rows."""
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
                training_start="2026-01-04",
                training_end="2026-01-05",
                subpopulations=populations,
            )


def test_dense_likelihood_mask() -> None:
    """Only retained finite values contribute likelihood despite generated grid cells."""
    model = make_model()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-04", "2026-01-05"], [0, None])},
        training_start="2026-01-04",
        training_end="2026-01-06",
    )
    with numpyro.handlers.seed(rng_seed=5), numpyro.handlers.trace() as trace:
        model.sample(population_size=1000, **data.model_kwargs)
    site = trace["counts_obs"]
    likelihood = np.asarray(site["fn"].log_prob(site["value"]))
    assert likelihood[3] < 0
    np.testing.assert_array_equal(likelihood[[0, 1, 2, 4, 5]], 0)


def test_unknown_process_and_unneeded_cutoff() -> None:
    """Reject keys absent from the model and cutoffs without reporting adjustment."""
    model = make_model()
    with pytest.raises(ValueError, match="Unknown observation"):
        prepare_model_data(
            model,
            {"absent": ObservationData([], [])},
            training_start="2026-01-04",
            training_end="2026-01-04",
        )
    with pytest.raises(ValueError, match="requires reporting adjustment"):
        prepare_model_data(
            model,
            {"counts": ObservationData([], [], reporting_cutoff_date="2026-01-05")},
            training_start="2026-01-04",
            training_end="2026-01-04",
        )
