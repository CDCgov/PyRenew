"""Complete dated count workflows using the planned synthetic examples."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from math import log10

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import polars as pl
import pytest

from pyrenew.ascertainment import IndependentAscertainment
from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import (
    MobilitySubpopulationInfections,
    PopulationInfections,
    RandomWalk,
    SubpopulationInfections,
    WeeklyTemporalProcess,
)
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import (
    ModelData,
    ObservationData,
    SubpopulationData,
    prepare_model_data,
    read_observations_from_frame,
)
from pyrenew.observation import (
    HierarchicalNormalNoise,
    NegativeBinomialNoise,
)
from pyrenew.randomvariable import DistributionalVariable, VectorizedVariable
from pyrenew.time import MMWR_WEEK
from test.test_helpers import (
    ConcreteMeasurementObservation,
    count_process,
    latent_builder,
)


def random_walk(name: str, sd: float) -> RandomWalk:
    """Create a random walk with a fixed innovation standard deviation.

    Returns
    -------
    RandomWalk
        Random walk with the specified innovation standard deviation.
    """
    return RandomWalk(innovation_sd_rv=DeterministicVariable(name, sd))


pytestmark = pytest.mark.integration


@pytest.mark.parametrize("negative_binomial", [False, True])
def test_fit_with_unavailable_reports(
    modeldata_model_factory: Callable[..., MultiSignalModel], negative_binomial: bool
) -> None:
    """Fit explicit unavailable zeros and predict complete counts for those dates."""
    model = modeldata_model_factory(reporting=True)
    process = model.observations["counts"]
    process.right_truncation_rv = DeterministicPMF(
        "reporting", jnp.array([0.0, 0.5, 0.5])
    )
    if negative_binomial:
        process.noise = NegativeBinomialNoise(
            DeterministicVariable("concentration", 5.0)
        )
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
                [4, 0, 0, 0],
                reporting_cutoff_date="2026-01-06",
            )
        },
    )
    model.run(
        num_warmup=20,
        num_samples=10,
        rng_key=jax.random.key(42),
        mcmc_args={"progress_bar": False},
        population_size=1000,
        **data.model_kwargs,
    )
    for gradient in jax.tree.leaves(model.mcmc.last_state.z_grad):
        assert np.all(np.isfinite(gradient))
    request = data.for_prediction(end_date="2026-01-09")
    samples = model.posterior_predictive(
        rng_key=jax.random.key(43),
        numpyro_predictive_args={"return_sites": request.return_sites},
        population_size=1000,
        **request.model_kwargs,
    )
    frame = request.to_frame(samples)
    unavailable = frame.filter(
        pl.col("period_end").is_in([date(2026, 1, 6), date(2026, 1, 7)])
        & (pl.col("quantity") == "expected")
    )
    assert unavailable.height == 20
    assert np.all(unavailable["value"].to_numpy() > 0)
    assert frame["period_end"].max() == date(2026, 1, 9)


def hospital_ed() -> tuple[MultiSignalModel, ModelData, int, date]:
    """Build and prepare the hospital ed example.

    Returns
    -------
    tuple[MultiSignalModel, ModelData, int, date]
        Model, prepared data, population size, and forecast endpoint.
    """
    builder = latent_builder(
        PopulationInfections,
        single_rt_process=random_walk("rt_innovation_sd", 0.03),
    )
    ascertainment = IndependentAscertainment(
        name="ed_ascertainment",
        rate_rvs={"ed_visits": DeterministicVariable("ed_baseline_rate", 0.04)},
        temporal_processes={
            "ed_visits": WeeklyTemporalProcess(
                random_walk("ed_ascertainment_sd", 0.05), start_dow=MMWR_WEEK
            )
        },
    )
    builder.add_ascertainment(ascertainment)
    builder.add_observation(
        count_process(
            "hospital",
            DeterministicVariable("hospital_rate", 0.02),
            aggregation="weekly",
            reporting=[0.2, 0.2, 0.2, 0.2, 0.2],
        )
    )
    builder.add_observation(
        count_process(
            "ed_visits",
            ascertainment.for_signal("ed_visits"),
            aggregation="daily",
            reporting=[0.4, 0.3, 0.2, 0.1],
        )
    )
    model = builder.build()
    population_size = 1_000_000
    forecast_end = date(2026, 1, 31)
    hospital_ed_frame = pl.DataFrame(
        {
            "observation": ["hospital", "hospital"] + ["ed_visits"] * 13,
            "date": [date(2026, 1, 10), date(2026, 1, 17)]
            + [date(2026, 1, day) for day in range(4, 18) if day != 7],
            "value": [120, 135, 0, None, 39, 42, 38, 45, 41, 43, 44, 40, 46, 42, 47],
        }
    )
    observations = read_observations_from_frame(hospital_ed_frame)
    observations["hospital"] = replace(
        observations["hospital"], reporting_cutoff_date=date(2026, 1, 19)
    )
    observations["ed_visits"] = replace(
        observations["ed_visits"], reporting_cutoff_date=date(2026, 1, 18)
    )

    model_data = prepare_model_data(
        model,
        observations,
    )

    return model, model_data, population_size, forecast_end


def mobility_counts() -> tuple[MultiSignalModel, ModelData, int, date]:
    """Build and prepare the mobility counts example.

    Returns
    -------
    tuple[MultiSignalModel, ModelData, int, date]
        Model, prepared data, population size, and forecast endpoint.
    """
    subpopulations = SubpopulationData(
        [("region_1", 0.3), ("region_2", 0.5), ("region_3", 0.2)]
    )
    mobility_matrix = jnp.array(
        [[0.90, 0.05, 0.10], [0.05, 0.90, 0.10], [0.05, 0.05, 0.80]]
    )
    builder = latent_builder(
        MobilitySubpopulationInfections,
        baseline_rt_process=random_walk("baseline_rt_sd", 0.02),
        subpop_rt_deviation_process=random_walk("regional_rt_sd", 0.01),
        mobility_matrix_rv=DeterministicVariable("mobility", mobility_matrix),
    )
    for name, rate in [("case_confirmations", 0.04), ("confirmed_deaths", 0.005)]:
        builder.add_observation(
            count_process(
                name,
                DeterministicVariable(f"{name}_rate", rate),
                subpop=True,
                aggregation="weekly",
            )
        )
    model = builder.build()
    population_size = 1_000_000
    forecast_end = date(2026, 7, 25)
    cases_deaths_frame = pl.DataFrame(
        [
            {
                "observation": name,
                "date": date(2026, 5, 23) + timedelta(weeks=week),
                "subpopulation": region,
                "value": base + week + region_index,
            }
            for name, base in [("case_confirmations", 80), ("confirmed_deaths", 10)]
            for week in range(8)
            for region_index, region in enumerate(["region_1", "region_2"])
        ]
    )
    observations = read_observations_from_frame(cases_deaths_frame)
    model_data = prepare_model_data(
        model,
        observations,
        subpopulations=subpopulations,
    )

    return model, model_data, population_size, forecast_end


@pytest.mark.parametrize(
    "build,fit_days,predict_days,future_rows",
    [(hospital_ed, 14, 28, 32), (mobility_counts, 56, 70, 24)],
)
def test_count_fit_predict(
    build: Callable[[], tuple[MultiSignalModel, ModelData, int, date]],
    fit_days: int,
    predict_days: int,
    future_rows: int,
) -> None:
    """Fit, extend latent paths, and compare labeled output with predictive arrays."""
    model, data, population_size, end = build()
    assert data.model_kwargs["n_days_post_init"] == fit_days
    model.run(
        num_warmup=20,
        num_samples=20,
        rng_key=jax.random.key(42),
        mcmc_args={"progress_bar": False},
        population_size=population_size,
        **data.model_kwargs,
    )
    request = data.for_prediction(end_date=end)
    assert request.model_kwargs["n_days_post_init"] == predict_days
    extra = ("latent_infections", "latent_infections_by_subpop")
    if build is hospital_ed:
        extra += ("ed_ascertainment_ed_visits", "hospital_predicted_daily")
    samples = model.posterior_predictive(
        rng_key=jax.random.key(43),
        numpyro_predictive_args={"return_sites": request.return_sites + extra},
        population_size=population_size,
        **request.model_kwargs,
    )
    frame = request.to_frame(samples)
    assert (
        frame.filter(pl.col("period_end") > data.training_end).height
        == 20 * future_rows
    )
    fitted = model.mcmc.get_samples()
    n_training = len(data.daily_dates)
    np.testing.assert_allclose(
        samples["latent_infections"][:, :n_training],
        fitted["latent_infections"],
        rtol=1e-5,
    )
    assert samples["latent_infections"].shape == (20, predict_days + data._n_init)
    for row in frame.iter_rows(named=True):
        name, draw = row["observation"], row["draw"]
        day = (row["period_end"] - request.daily_dates[0]).days
        if model.observations[name].aggregation == "weekly":
            offset = (6 - request.daily_dates[0].weekday()) % 7
            index = (day - offset - 6) // 7
        else:
            index = day
        values = samples[
            f"{name}_{'predicted' if row['quantity'] == 'expected' else 'obs'}"
        ]
        expected = (
            values[draw, index]
            if row["subpopulation"] is None
            else values[draw, index, data.subpopulations.index(row["subpopulation"])]
        )
        assert row["value"] == float(expected)
    if build is hospital_ed:
        np.testing.assert_allclose(
            samples["ed_ascertainment_ed_visits"][:, :n_training],
            fitted["ed_ascertainment_ed_visits"],
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            samples["hospital_predicted_daily"],
            samples["latent_infections"] * 0.02,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            samples["ed_visits_predicted"],
            samples["latent_infections"] * samples["ed_ascertainment_ed_visits"],
            rtol=1e-5,
        )
        with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
            model.sample(population_size=population_size, **data.model_kwargs)
        hospital_prop = np.ones(n_training)
        hospital_prop[-2:] = [0.8, 0.6]
        ed_prop = np.ones(n_training)
        ed_prop[-2:] = [0.9, 0.7]
        np.testing.assert_allclose(
            trace["hospital_predicted_daily"]["value"],
            trace["latent_infections"]["value"] * 0.02 * hospital_prop,
        )
        np.testing.assert_allclose(
            trace["ed_visits_predicted"]["value"],
            trace["latent_infections"]["value"]
            * trace["ed_ascertainment_ed_visits"]["value"]
            * ed_prop,
        )
    else:
        assert data.subpopulations.names == ("region_1", "region_2", "region_3")
        assert (
            frame.filter(
                (pl.col("period_end") > data.training_end)
                & (pl.col("subpopulation") == "region_3")
            ).height
            == 20 * 8
        )


def hospital_wastewater() -> tuple[MultiSignalModel, ModelData, int, date]:
    """Build and prepare the hospital and wastewater example.

    Returns
    -------
    tuple[MultiSignalModel, ModelData, int, date]
        Model, prepared data, population size, and forecast endpoint.
    """

    subpopulations = SubpopulationData(
        [
            ("Plant A catchment", 0.20),
            ("Plant B catchment", 0.30),
            ("Remaining population", 0.50),
        ],
        name="Example state",
    )
    builder = latent_builder(
        SubpopulationInfections,
        baseline_rt_process=random_walk("baseline_rt_sd", 0.03),
        subpop_rt_deviation_process=random_walk("catchment_rt_sd", 0.02),
    )
    builder.add_observation(
        count_process(
            "hospital",
            DeterministicVariable("hospital_rate", 0.02),
            aggregation="weekly",
        )
    )
    builder.add_observation(
        ConcreteMeasurementObservation(
            name="wastewater",
            temporal_pmf_rv=DeterministicPMF("shedding", jnp.array([1.0])),
            log10_scale=log10(500.0),
            noise=HierarchicalNormalNoise(
                sensor_mode_rv=VectorizedVariable(
                    "sensor_modes",
                    DistributionalVariable("sensor_mode", dist.Normal(0, 0.5)),
                ),
                sensor_sd_rv=VectorizedVariable(
                    "sensor_sds",
                    DistributionalVariable("sensor_sd", dist.LogNormal(-1, 0.2)),
                ),
            ),
        )
    )
    model = builder.build()
    population_size = 1_000_000
    forecast_end = date(2026, 1, 24)
    hospital_wastewater_frame = pl.DataFrame(
        {
            "observation": ["hospital", "hospital"] + ["wastewater"] * 5,
            "date": [date(2026, 1, day) for day in [10, 17, 5, 5, 6, 8, 11]],
            "subpopulation": [
                None,
                None,
                "Plant A catchment",
                "Plant A catchment",
                "Plant B catchment",
                "Plant A catchment",
                "Plant A catchment",
            ],
            "sensor": [
                None,
                None,
                "Plant A / Lab 1",
                "Plant A / Lab 2",
                "Plant B / Lab 1",
                "Plant A / Lab 1",
                "Plant A / Lab 2",
            ],
            "value": [120.0, 135.0, -0.8, -0.6, -1.1, -0.4, None],
        }
    )
    observations = read_observations_from_frame(hospital_wastewater_frame)
    model_data = prepare_model_data(
        model,
        observations,
        subpopulations=subpopulations,
    )

    return model, model_data, population_size, forecast_end


def test_measurement_fit_predict() -> None:
    """Extend the hospital/wastewater fit with fixed sensor meanings and labels."""
    model, data, population_size, end = hospital_wastewater()
    args = data.model_kwargs["wastewater"]
    np.testing.assert_allclose(args["obs"], [-0.8, -0.6, -1.1, -0.4])
    np.testing.assert_array_equal(args["times"], [4, 4, 5, 7])
    np.testing.assert_array_equal(args["subpop_indices"], [0, 0, 1, 0])
    np.testing.assert_array_equal(args["sensor_indices"], [0, 1, 2, 0])
    model.run(
        num_warmup=20,
        num_samples=20,
        rng_key=jax.random.key(42),
        mcmc_args={"progress_bar": False},
        population_size=population_size,
        **data.model_kwargs,
    )
    request = data.for_prediction(end_date=end)
    samples = model.posterior_predictive(
        rng_key=jax.random.key(43),
        numpyro_predictive_args={
            "return_sites": request.return_sites + ("latent_infections_by_subpop",)
        },
        population_size=population_size,
        **request.model_kwargs,
    )
    frame = request.to_frame(samples)
    assert frame.filter(pl.col("period_end") > data.training_end).height == 20 * 37
    future_noisy = frame.filter(
        (pl.col("period_end") > data.training_end)
        & (pl.col("observation") == "wastewater")
        & (pl.col("quantity") == "posterior_predictive")
    )
    assert future_noisy.height == 20 * 21
    missing = frame.filter(
        (pl.col("observation") == "wastewater")
        & (pl.col("period_end") == date(2026, 1, 11))
    )
    assert missing.height == 20 * 2
    assert missing.filter(pl.col("quantity") == "posterior_predictive")[
        "sensor"
    ].unique().to_list() == ["Plant A / Lab 2"]
    assert request.sensor_labels == data.sensor_labels
    assert samples["wastewater_predicted"].shape == (20, 24, 3)
    np.testing.assert_allclose(
        samples["latent_infections_by_subpop"][:, :17],
        model.mcmc.get_samples()["latent_infections_by_subpop"],
        rtol=1e-5,
    )
    noisy_targets = (
        request.output_rows.filter(
            (pl.col("observation") == "wastewater")
            & (pl.col("quantity") == "posterior_predictive")
        )
        .select("period_end", "subpopulation", "sensor")
        .rows()
    )
    for row in frame.filter(pl.col("observation") == "wastewater").iter_rows(
        named=True
    ):
        if row["quantity"] == "expected":
            index = (row["period_end"] - request.daily_dates[0]).days
            expected = samples["wastewater_predicted"][
                row["draw"], index, data.subpopulations.index(row["subpopulation"])
            ]
        else:
            index = noisy_targets.index(
                (row["period_end"], row["subpopulation"], row["sensor"])
            )
            expected = samples["wastewater_obs"][row["draw"], index]
        assert row["value"] == float(expected)
