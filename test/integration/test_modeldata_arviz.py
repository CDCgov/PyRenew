"""Fit and forecast with separate calendars, retained draws, and ArviZ diagnostics."""

from collections.abc import Callable
from unittest.mock import Mock

import arviz_base as az
import arviz_plots as azp
import arviz_stats as azs
import jax
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
import xarray as xr
from numpyro.infer import MCMC, NUTS

from pyrenew.ascertainment import IndependentAscertainment
from pyrenew.deterministic import DeterministicVariable
from pyrenew.latent import RandomWalk, WeeklyTemporalProcess
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, prepare_model_data
from pyrenew.modeldata.arviz import _sample_stats, _to_datatree


@pytest.mark.integration
def test_multichain_thinned_conversion(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conversion uses the retained draws and dates without predictive sampling."""
    model = modeldata_model_factory()
    ascertainment = IndependentAscertainment(
        "asc",
        {"counts": DeterministicVariable("rate", 0.1)},
        temporal_processes={
            "counts": WeeklyTemporalProcess(
                RandomWalk(DeterministicVariable("asc_sd", 0.02)), start_dow=6
            )
        },
    )
    model.ascertainment_models["asc"] = ascertainment
    model.observations["counts"].ascertainment_rate_rv = ascertainment.for_signal(
        "counts"
    )
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-08", "2026-01-16"], [1, 2])},
        population_size=1000,
    )
    model.run(
        num_warmup=20,
        num_samples=12,
        rng_key=jax.random.key(19),
        mcmc_args={
            "num_chains": 2,
            "thinning": 2,
            "chain_method": "sequential",
            "progress_bar": False,
        },
        **data.model_kwargs,
    )
    output = data.prepare_prediction(end_date="2026-01-25")
    samples = model.posterior_predictive(
        rng_key=jax.random.key(20),
        numpyro_predictive_args={"return_sites": output.return_sites},
        **output.model_kwargs,
    )
    predicted = model.predict(data, rng_key=jax.random.key(20), end_date="2026-01-25")
    selected = model.predict(
        data,
        rng_key=jax.random.key(20),
        end_date="2026-01-25",
        posterior_sites=["latent_infections"],
        prediction_sites=["counts_obs", "asc_counts_weekly"],
    )
    for group, sites in (
        ("posterior", ["latent_infections"]),
        ("predictions", ["counts_obs", "asc_counts_weekly"]),
    ):
        assert set(selected[group].data_vars) == set(sites)
        for site in sites:
            xr.testing.assert_identical(
                selected[group][site],
                predicted[group][site].drop_vars(
                    [
                        name
                        for name in predicted[group][site].coords
                        if name not in selected[group][site].coords
                    ]
                ),
            )
    executions = []
    original_model = model.mcmc.sampler.model

    def counted_model(*args: object, **kwargs: object) -> object:
        """Count any model executions during conversion.

        Returns
        -------
        object
            Original model's return value.
        """
        executions.append(1)
        return original_model(*args, **kwargs)

    monkeypatch.setattr(model.mcmc.sampler, "_model", counted_model)
    get_samples = Mock(wraps=model.mcmc.get_samples)
    monkeypatch.setattr(model.mcmc, "get_samples", get_samples)
    result = _to_datatree(
        data, prediction=output, posterior=model.mcmc, predictions=samples
    )
    xr.testing.assert_equal(predicted, result)
    assert predicted.attrs == result.attrs
    assert not executions
    get_samples.assert_called_once_with(group_by_chain=True)
    assert result["posterior"].sizes["chain"] == 2
    assert result["posterior"].sizes["draw"] == 6
    assert result["sample_stats"]["diverging"].shape == (2, 6)
    np.testing.assert_array_equal(
        result["sample_stats"]["diverging"],
        model.mcmc.get_extra_fields(group_by_chain=True)["diverging"],
    )
    for site in ("latent_infections", "asc_counts"):
        np.testing.assert_allclose(
            result["predictions"][site], samples[site].reshape(2, 6, 21)[:, :, 3:]
        )
        assert result["posterior"][site].sizes["date"] == 9
        assert result["predictions"][site].sizes["date"] == 18
    assert result["predictions"]["asc_counts_weekly"].coords[
        "asc_counts_weekly_period_start"
    ].values[0] == np.datetime64("2026-01-04")
    observed = result["observed_data"]["counts_obs"]
    assert observed.values.tolist()[0] == 1
    assert np.isnan(observed.values[1:-1]).all()
    assert observed.values.tolist()[-1] == 2
    assert result["predictions"]["latent_infections"].quantile(
        [0.05, 0.5, 0.95], dim=("chain", "draw")
    ).sizes == {"quantile": 3, "date": 18}
    parameter = next(
        site
        for site in model.mcmc.get_samples()
        if "innovation" in site or "decentered" in site
    )
    summary = azs.summary(result, var_names=[parameter], round_to="none")
    assert not summary.empty
    azp.plot_trace(result, var_names=[parameter], backend="matplotlib")
    plt.close("all")
    fitted_only = model.to_datatree(data)
    for group in fitted_only.children:
        xr.testing.assert_identical(
            fitted_only[group].to_dataset().assign_attrs(created_at=None),
            result[group].to_dataset().assign_attrs(created_at=None),
        )
    assert "predictions" not in fitted_only.children
    assert "prediction_end" not in fitted_only.attrs
    initialized = model.to_datatree(data, include_initialization=True)
    assert initialized["posterior"].sizes["history_date"] == len(data.daily_dates)
    selected_fit = model.to_datatree(data, posterior_sites=["latent_infections"])
    xr.testing.assert_identical(
        selected_fit["posterior"]["latent_infections"],
        result["posterior"]["latent_infections"].drop_vars(
            "counts_predicted__used_in_likelihood", errors="ignore"
        ),
    )
    assert not executions


@pytest.mark.integration
def test_diagnostics_match_arviz() -> None:
    """Compare actual retained NUTS diagnostics against ArviZ's converter."""

    def normal_model() -> None:
        """Sample a scalar with a normal prior."""
        numpyro.sample("x", dist.Normal())

    posterior = MCMC(
        NUTS(normal_model, max_tree_depth=3),
        num_warmup=10,
        num_samples=12,
        thinning=2,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    posterior.run(
        jax.random.key(24),
        extra_fields=(
            "potential_energy",
            "energy",
            "num_steps",
            "accept_prob",
            "adapt_state.step_size",
        ),
    )
    expected = az.from_numpyro(posterior)["sample_stats"].to_dataset()
    actual = _sample_stats(posterior, (2, 6))
    xr.testing.assert_equal(actual, expected)
