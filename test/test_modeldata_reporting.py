"""Reporting availability in fitting arrays, inspection, and prediction."""

from collections.abc import Callable
from datetime import date

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import polars as pl
import pytest
from numpyro.infer.util import log_density

from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from pyrenew.observation import NegativeBinomialNoise
from pyrenew.randomvariable import DistributionalVariable


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("pmf_type", [DeterministicPMF, DeterministicVariable])
@pytest.mark.parametrize(
    "pmf,cutoff,available",
    [
        ([0.5, 0.5], "2026-01-05", [True, True, False, False]),
        ([0.0, 0.5, 0.5], "2026-01-07", [True, True, True, False]),
        ([0.5, 0.0, 0.5], "2026-01-07", [True, True, True, True]),
        ([0.5, 0.5], "2025-12-31", [False, False, False, False]),
        ([0.0, 0.5, 0.5], "2026-01-09", [True, True, True, True]),
    ],
)
def test_daily_reporting_availability(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
    pmf_type: type[DeterministicPMF] | type[DeterministicVariable],
    pmf: list[float],
    cutoff: str,
    available: list[bool],
) -> None:
    """Keep source values while excluding only reporting-unavailable fitting rows."""
    model = modeldata_model_factory(subpop=subpop, irregular=irregular, reporting=True)
    model.observations["counts"].right_truncation_rv = pmf_type(
        "reporting", jnp.array(pmf)
    )
    supplied = ObservationData(
        ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
        [7, 0, 8, 0],
        subpopulations=["A", "B", "A", "B"] if subpop else None,
        reporting_cutoff_date=cutoff,
    )
    data = prepare_model_data(
        model,
        {"counts": supplied},
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)]) if subpop else None,
    )
    selected = np.asarray(available)
    values = np.array(supplied.values)
    populations = np.array([0, 1, 0, 1])
    args = data.model_kwargs["counts"]
    if irregular:
        np.testing.assert_array_equal(args["obs"], values[selected])
        np.testing.assert_array_equal(
            args["period_end_times"], np.arange(3, 7)[selected]
        )
        if subpop:
            np.testing.assert_array_equal(args["subpop_indices"], populations[selected])
    else:
        expected = np.full((7, 2) if subpop else (7,), np.nan)
        indices = np.arange(3, 7)[selected]
        expected[(indices, populations[selected]) if subpop else indices] = values[
            selected
        ]
        np.testing.assert_array_equal(args["obs"], expected)
    inspected = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert inspected["value"].to_list() == [7, 0, 8, 0]
    assert inspected["source_row"].to_list() == [0, 1, 2, 3]
    assert inspected["used_in_likelihood"].to_list() == available
    assert supplied.values == (7, 0, 8, 0)
    assert data.training_start == date(2026, 1, 4)
    assert data.training_end == date(2026, 1, 7)


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_weekly_reporting_availability(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
) -> None:
    """Keep a partially reportable week and exclude wholly unavailable weeks."""
    model = modeldata_model_factory(
        subpop=subpop, irregular=irregular, weekly=True, reporting=True
    )
    model.observations["counts"].right_truncation_rv = DeterministicVariable(
        "reporting", jnp.array([0.0, 0.5, 0.5])
    )
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10", "2026-01-17", "2026-01-24"],
                [4, 0, 9],
                subpopulations=["B", "A", "B"] if subpop else None,
                reporting_cutoff_date="2026-01-07",
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)]) if subpop else None,
    )
    args = data.model_kwargs["counts"]
    if irregular:
        np.testing.assert_array_equal(args["obs"], [4])
        np.testing.assert_array_equal(args["period_end_times"], [9])
        if subpop:
            np.testing.assert_array_equal(args["subpop_indices"], [1])
    else:
        expected = (
            [[np.nan, 4], [np.nan, np.nan], [np.nan, np.nan]]
            if subpop
            else [4, np.nan, np.nan]
        )
        np.testing.assert_array_equal(args["obs"], expected)
    inspected = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert inspected["used_in_likelihood"].to_list() == [True, False, False]
    assert inspected["value"].to_list() == [4, 0, 9]
    assert data.training_end == date(2026, 1, 24)
    request = data.prepare_prediction(end_date="2026-01-31")
    targets = request.output_rows.filter(pl.col("quantity") == "posterior_predictive")
    assert set(targets["period_end"]) == {
        date(2026, 1, day) for day in (10, 17, 24, 31)
    }
    assert request.model_kwargs["counts"]["obs"] is None
    assert request.model_kwargs["counts"]["right_truncation_offset"] is None
    if irregular:
        np.testing.assert_array_equal(
            request.model_kwargs["counts"]["period_end_times"],
            [9, 16, 23] + [30] * (2 if subpop else 1),
        )


@pytest.mark.parametrize("irregular", [False, True])
def test_estimated_reporting_pmf_is_not_sampled(
    modeldata_model_factory: Callable[..., MultiSignalModel], irregular: bool
) -> None:
    """Without a fixed PMF, exclude post-cutoff dates without drawing parameters."""
    model = modeldata_model_factory(irregular=irregular, reporting=True)
    model.observations["counts"].right_truncation_rv = DistributionalVariable(
        "reporting", dist.Dirichlet(jnp.ones(3))
    )
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-04", "2026-01-05", "2026-01-06"],
                [1, 0, 0],
                reporting_cutoff_date="2026-01-05",
            )
        },
        population_size=1000,
    )
    np.testing.assert_array_equal(
        data.model_kwargs["counts"]["obs"],
        [1, 0] if irregular else [np.nan, np.nan, np.nan, 1, 0, np.nan],
    )
    inspected = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert inspected["used_in_likelihood"].to_list() == [True, True, False]


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("negative_binomial", [False, True])
def test_reporting_exclusion_likelihood_and_gradients(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
    negative_binomial: bool,
) -> None:
    """Explicit zeros and missing reports give the same finite, correct gradients."""
    model = modeldata_model_factory(subpop=subpop, irregular=irregular, reporting=True)
    process = model.observations["counts"]
    process.right_truncation_rv = DeterministicPMF(
        "reporting", jnp.array([0.0, 0.5, 0.5])
    )
    rate_prior = dist.Beta(2.0, 8.0)
    concentration_prior = dist.LogNormal(1.0, 0.5)
    process.ascertainment_rate_rv = DistributionalVariable("rate", rate_prior)
    if negative_binomial:
        process.noise = NegativeBinomialNoise(
            DistributionalVariable("concentration", concentration_prior)
        )
    infections = jnp.arange(1.0, 8.0) * 100
    if subpop:
        infections = jnp.stack([infections, 2 * infections], axis=1)
    results = []
    for values in ([4, 0, 0, 0], [4, 0, None, None], [4, 0]):
        data = prepare_model_data(
            model,
            {
                "counts": ObservationData(
                    ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"][
                        : len(values)
                    ],
                    values,
                    subpopulations=["A", "B", "A", "B"][: len(values)]
                    if subpop
                    else None,
                    reporting_cutoff_date="2026-01-06",
                )
            },
            population_size=1000,
            subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)])
            if subpop
            else None,
        )

        def log_p(parameters: jnp.ndarray) -> jnp.ndarray:
            """Evaluate the prepared likelihood and priors at given parameters.

            Returns
            -------
            jnp.ndarray
                Joint log probability for the prepared observations.
            """
            params = {"rate": parameters[0]}
            if negative_binomial:
                params["concentration"] = parameters[1]
            return log_density(
                process.sample,
                (infections[: len(data.daily_dates)],),
                data.model_kwargs["counts"],
                params,
            )[0]

        result = jax.value_and_grad(log_p)(jnp.array([0.1, 5.0]))
        assert np.all(np.isfinite(result[0]))
        assert np.all(np.isfinite(result[1]))
        results.append(result)

    def reference_log_p(parameters: jnp.ndarray) -> jnp.ndarray:
        """Score only the two reportable dates, including their priors.

        Returns
        -------
        jnp.ndarray
            Joint log probability calculated without unavailable observations.
        """
        rate, concentration = parameters
        means = rate * jnp.array([400.0, 500.0 if subpop else 250.0])
        noise = (
            dist.NegativeBinomial2(means, concentration)
            if negative_binomial
            else dist.Poisson(means)
        )
        value = noise.log_prob(jnp.array([4.0, 0.0])).sum() + rate_prior.log_prob(rate)
        if negative_binomial:
            value = value + concentration_prior.log_prob(concentration)
        return value

    expected = jax.value_and_grad(reference_log_p)(jnp.array([0.1, 5.0]))
    for value, gradient in results:
        np.testing.assert_allclose(value, expected[0])
        np.testing.assert_allclose(gradient, expected[1])
