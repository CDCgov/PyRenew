"""Dated conversion preserves samples, original observations, and independent calendars."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from unittest.mock import Mock

import arviz_base as az
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from numpyro.infer import MCMC

from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from pyrenew.modeldata.arviz import _label_dataset
from pyrenew.modeldata.coordinates import _SiteCoordinates


@pytest.fixture
def posterior_factory() -> Callable[..., MCMC]:
    """Supply retained samples without fitting; integration tests exercise real MCMC.

    Returns
    -------
    Callable[..., MCMC]
        Factory for mock fitted-sample providers.
    """

    def make(samples: dict[str, NDArray] | None = None) -> MCMC:
        """Build a fitted-sample provider with two chains and three retained draws.

        Returns
        -------
        MCMC
            Mock MCMC object returning the supplied samples.
        """
        posterior = Mock(spec=MCMC)
        posterior.get_samples.return_value = (
            {"parameter": np.arange(6).reshape(2, 3)} if samples is None else samples
        )
        posterior.get_extra_fields.return_value = {
            "diverging": np.zeros((2, 3), dtype=bool)
        }
        posterior.sampler = Mock(_max_tree_depth=3, model=None)
        return posterior

    return make


@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("subpop", [False, True])
def test_count_conversion(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
    irregular: bool,
    subpop: bool,
) -> None:
    """Distinct array values keep their chain, draw, date, and population positions."""
    data = prepare_model_data(
        modeldata_model_factory(subpop=subpop, irregular=irregular),
        {
            "counts": ObservationData(
                ["2026-01-05", "2026-01-04"],
                [None, 0],
                subpopulations=["A", "B"] if subpop else None,
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)], name="Region")
        if subpop
        else None,
    )
    output = data.for_output(end_date="2026-01-06")
    samples = {
        site: np.arange(
            6 * np.prod(coords.event_shape, dtype=int), dtype=np.float32
        ).reshape((6,) + coords.event_shape)
        for site, coords in output._prediction_site_coordinates.items()
        if site in output.return_sites
    }
    samples["extra_vector"] = np.arange(12).reshape(6, 2)
    samples["extra_scalar"] = np.arange(6)
    copies = {site: value.copy() for site, value in samples.items()}
    fitted_infections = np.arange(30).reshape(2, 3, 5)
    posterior = posterior_factory(
        {
            "parameter": np.arange(6).reshape(2, 3),
            "latent_infections": fitted_infections,
        }
    )
    result = output.to_datatree(posterior=posterior, predictions=samples)
    posterior.get_samples.assert_called_once_with(group_by_chain=True)
    posterior.get_extra_fields.assert_called_once_with(group_by_chain=True)
    assert set(result.children) == {
        "posterior",
        "sample_stats",
        "observed_data",
        "predictions",
    }
    assert result["posterior"].sizes["date"] == 2
    assert result["predictions"].sizes["date"] == 3
    assert result.attrs["prediction_end"] == "2026-01-06"
    infections = result["predictions"]["latent_infections"]
    assert infections.sel(date=slice("2026-01-05", "2026-01-06")).shape == (2, 3, 2)
    np.testing.assert_array_equal(
        infections, samples["latent_infections"].reshape(2, 3, 6)[:, :, 3:]
    )
    assert infections.dtype == np.float32
    np.testing.assert_array_equal(
        result["predictions"]["extra_vector"], samples["extra_vector"].reshape(2, 3, 2)
    )
    assert result["predictions"]["extra_scalar"].dims == ("chain", "draw")
    counts = result["predictions"]["counts_obs"]
    assert counts.coords["counts_obs__valid"].all()
    assert int(counts.coords["counts_obs__used_in_likelihood"].sum()) == 1
    if subpop:
        assert result["predictions"]["subpopulation"].values.tolist() == ["B", "A"]
        assert counts.attrs["population"] == "Region"
    if irregular:
        assert result["observed_data"].sizes["counts_row"] == 2
        assert result["observed_data"]["counts_row_source_row"].values.tolist() == [
            1,
            0,
        ]
        np.testing.assert_array_equal(
            result["observed_data"]["counts_obs"], [0, np.nan]
        )
    initialized = output.to_datatree(
        posterior=posterior, predictions=samples, include_initialization=True
    )
    np.testing.assert_array_equal(
        initialized["posterior"]["latent_infections"], fitted_infections
    )
    np.testing.assert_array_equal(
        initialized["predictions"]["latent_infections"].sel(
            history_date=slice("2026-01-04", None)
        ),
        infections,
    )
    for site in samples:
        np.testing.assert_array_equal(samples[site], copies[site])


def test_measurement_rows(
    modeldata_measurement_model: MultiSignalModel,
    posterior_factory: Callable[..., MCMC],
) -> None:
    """All supplied rows and repeated sensor dates survive execution-row filtering."""
    data = prepare_model_data(
        modeldata_measurement_model,
        {
            "measure": ObservationData(
                ["2026-01-04", "2026-01-04", "2026-01-05"],
                [-1.0, None, -0.5],
                subpopulations=["A", "A", "B"],
                sensors=["Shared", "New", "Shared"],
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    output = data.for_output(end_date="2026-01-06")
    assert output._fitted_site_coordinates["measure_obs"].event_shape == (2,)
    samples = {
        "measure_predicted": np.arange(72).reshape(6, 6, 2) - 100.0,
        "measure_obs": np.arange(36).reshape(6, 6) - 50.0,
    }
    result = output.to_datatree(posterior=posterior_factory(), predictions=samples)
    observed = result["observed_data"]["measure_obs"]
    np.testing.assert_array_equal(observed, [np.nan, -1.0, -0.5])
    assert observed.measure_row_sensor.values.tolist() == ["New", "Shared", "Shared"]
    assert observed.measure_row_source_row.values.tolist() == [1, 0, 2]
    assert observed.coords["measure_obs__used_in_likelihood"].values.tolist() == [
        False,
        True,
        True,
    ]
    expected = result["predictions"]["measure_predicted"]
    assert expected.dims == ("chain", "draw", "date", "subpopulation")
    assert expected.coords["measure_predicted__used_in_likelihood"].values.tolist() == [
        [True, False],
        [False, True],
        [False, False],
    ]
    np.testing.assert_array_equal(
        result["predictions"]["measure_obs"], samples["measure_obs"].reshape(2, 3, 6)
    )


def test_reporting_exclusions_and_validity(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
) -> None:
    """Calendar validity, draw-specific validity, and fitting participation differ."""
    model = modeldata_model_factory(irregular=True, reporting=True)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-04", "2026-01-05", "2026-01-06"],
                [0, None, 7],
                reporting_cutoff_date="2026-01-04",
            )
        },
        population_size=1000,
    )
    output = data.for_output(end_date="2026-01-07")
    assert output._fitted_site_coordinates["counts_obs"].event_shape == (1,)
    posterior = posterior_factory()
    counts = np.ones((6, 4), dtype=np.int32)
    means = np.ones((6, 7))
    means[2, 3] = np.nan
    result = output.to_datatree(
        posterior=posterior,
        predictions={"counts_obs": counts, "counts_predicted": means},
    )
    np.testing.assert_array_equal(result["observed_data"]["counts_obs"], [0, np.nan, 7])
    assert result["observed_data"][
        "counts_obs__used_in_likelihood"
    ].values.tolist() == [True, False, False]
    valid = result["predictions"]["counts_obs__valid"].values
    assert valid.sum() == valid.size - 1
    assert not valid[0, 2, 0]
    assert result["predictions"]["counts_obs"].dtype == np.int32
    subset = output.to_datatree(posterior=posterior, predictions={"counts_obs": counts})
    assert subset["predictions"]["counts_obs__valid"].all()


def test_subsets_empty_and_shape_errors(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
) -> None:
    """Validate known shapes while allowing empty events, extra sites, and no predictions."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    )
    output = data.for_output(end_date="2026-01-06")
    posterior = posterior_factory()
    for bad in (
        np.zeros((5, 6)),
        np.zeros((6, 3)),
        np.zeros((6, 1, 6)),
        np.zeros((0, 6)),
    ):
        with pytest.raises(
            ValueError, match="predictions, site 'counts_obs': expected shape"
        ):
            output.to_datatree(posterior=posterior, predictions={"counts_obs": bad})
    result = output.to_datatree(posterior=posterior)
    assert "predictions" not in result.children
    assert "prediction_end" not in result.attrs
    empty = output.to_datatree(posterior=posterior, predictions={})
    assert empty["predictions"].sizes == {"chain": 2, "draw": 3}
    empty_events = output.to_datatree(
        posterior=posterior, predictions={"unknown": np.empty((6, 0))}
    )
    assert empty_events["predictions"]["unknown"].shape == (2, 3, 0)
    with pytest.raises(ValueError, match="posterior, site 'latent_infections'"):
        output.to_datatree(
            posterior=posterior_factory({"latent_infections": np.zeros((2, 3, 1))})
        )


def test_initialization_and_conflicting_coordinates(
    modeldata_model_factory, posterior_factory
):
    """Omit initialization trajectories by default and reject conflicting shared labels."""
    model = modeldata_model_factory()
    data = prepare_model_data(
        model, {"counts": ObservationData(["2026-01-04"], [1])}, population_size=1000
    )
    output = data.for_output()
    init_site = f"{model.latent.name}::I0_init"
    posterior = posterior_factory(
        {init_site: np.ones((2, 3, 3)), "initial_parameter": np.ones((2, 3))}
    )
    assert init_site not in output.to_datatree(posterior=posterior)["posterior"]
    assert "initial_parameter" in output.to_datatree(posterior=posterior)["posterior"]
    assert output.to_datatree(posterior=posterior, include_initialization=True)[
        "posterior"
    ][init_site].shape == (2, 3, 3)
    record = output._prediction_site_coordinates["latent_infections"]
    output = replace(
        output,
        _prediction_site_coordinates={
            **output._prediction_site_coordinates,
            "conflict": replace(record, coordinates=((date(2000, 1, 1),) * 4,)),
        },
    )
    with pytest.raises(ValueError, match="conflicting coordinate 'history_date'"):
        output.to_datatree(
            posterior=posterior,
            predictions={
                "latent_infections": np.zeros((6, 4)),
                "conflict": np.zeros((6, 4)),
            },
            include_initialization=True,
        )
    with pytest.raises(ValueError, match="conflicts with a site name"):
        output.to_datatree(
            posterior=posterior,
            predictions={"date": np.ones(6), "latent_infections": np.ones((6, 4))},
        )


def test_period_selection() -> None:
    """Latent periods retain partial boundaries while observation weeks stay complete."""
    ends = (date(2026, 1, 10), date(2026, 1, 17))
    starts = (date(2026, 1, 4), date(2026, 1, 11))
    record = _SiteCoordinates(
        (2,),
        ("period_end",),
        (ends,),
        (("period_start", ("period_end",), starts),),
        period_selection="overlap",
    )
    for rule, expected in (("overlap", [10, 20]), ("complete", [20])):
        values = np.array([10, 20])
        result = _label_dataset(
            {"x": values},
            {"x": replace(record, period_selection=rule)},
            group="observed_data",
            training_start=date(2026, 1, 8),
            include_initialization=False,
            sample_shape=(),
            population=None,
        )
        np.testing.assert_array_equal(result.x, expected)
        assert np.shares_memory(result.x.values, values)


@pytest.mark.parametrize("weekly", [False, True])
def test_result_array_ownership(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
    weekly: bool,
) -> None:
    """Exports share NumPy samples; deep copies permit isolated value edits."""
    data = prepare_model_data(
        modeldata_model_factory(weekly=weekly),
        {"counts": ObservationData(["2026-01-10"], [1])},
        population_size=1000,
    )
    output = data.for_output(end_date="2026-01-17")
    fitted = np.ones((2, 3, len(data.daily_dates)))
    predictions = {
        "latent_infections": np.full((6, len(output.daily_dates)), 3.0),
        "counts_obs": np.full(
            (6,) + output._prediction_site_coordinates["counts_obs"].event_shape, 4.0
        ),
    }
    result = output.to_datatree(
        posterior=posterior_factory({"latent_infections": fitted}),
        predictions=predictions,
    )
    assert np.shares_memory(result["posterior"]["latent_infections"].values, fitted)
    for name, values in predictions.items():
        assert np.shares_memory(result["predictions"][name].values, values)
    np.testing.assert_array_equal(fitted, 1.0)
    np.testing.assert_array_equal(predictions["latent_infections"], 3.0)
    np.testing.assert_array_equal(predictions["counts_obs"], 4.0)
    predictions["latent_infections"][0, -1] = 7.0
    assert result["predictions"]["latent_infections"].values[0, 0, -1] == 7.0
    result["posterior"]["latent_infections"].values[0, 0, -1] = 8.0
    assert fitted[0, 0, -1] == 8.0
    observed = result["observed_data"]["counts_obs"].values
    with pytest.raises(ValueError, match="read-only"):
        observed[...] = 99
    editable = result.copy(deep=True)
    for group in result.children:
        for name in result[group].data_vars:
            assert not np.shares_memory(
                editable[group][name].values, result[group][name].values
            )
    editable["predictions"]["latent_infections"].values[...] = 99
    editable["observed_data"]["counts_obs"].values[...] = 99
    assert result["predictions"]["latent_infections"].values[0, 0, -1] == 7.0
    np.testing.assert_array_equal(observed, [1])


def test_jax_results_can_be_copied_for_editing(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
) -> None:
    """An explicit deep copy makes converted JAX samples independently editable."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    )
    values = jnp.ones((2, 3, len(data.daily_dates)))
    result = data.for_output().to_datatree(
        posterior=posterior_factory({"latent_infections": values})
    )
    editable = result.copy(deep=True)
    editable["posterior"]["latent_infections"].values[...] = 99
    np.testing.assert_array_equal(result["posterior"]["latent_infections"], 1.0)
    np.testing.assert_array_equal(values, 1.0)


@pytest.mark.parametrize("max_depth", [None, 3, (8, 3)])
def test_sampler_statistics(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
    max_depth: int | tuple[int, int] | None,
) -> None:
    """Retained diagnostics keep sample axes and ArviZ's names and signs."""
    output = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    ).for_output()
    posterior = posterior_factory()
    posterior.sampler._max_tree_depth = max_depth
    energy = np.arange(6.0).reshape(2, 3)
    posterior.get_extra_fields.return_value = {
        "potential_energy": energy,
        "energy": energy + 1,
        "num_steps": np.array([[1, 3, 7], [2, 4, 6]]),
        "accept_prob": np.full((2, 3), 0.8),
        "adapt_state.step_size": np.full((2, 3), 0.1),
        "nested": {"x": energy},
        "tuple_stat": (energy,),
    }
    with az.rc_context({"data.sample_dims": ["sample"], "data.index_origin": 1}):
        result = output.to_datatree(posterior=posterior)
    stats = result["sample_stats"]
    assert stats.sizes == {"chain": 2, "draw": 3}
    assert stats["chain"].values.tolist() == [0, 1]
    assert stats["draw"].values.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(stats["lp"], -energy)
    np.testing.assert_array_equal(stats["energy"], energy + 1)
    np.testing.assert_allclose(stats["acceptance_rate"], 0.8)
    np.testing.assert_allclose(stats["step_size"], 0.1)
    np.testing.assert_array_equal(stats["tree_depth"], [[1, 2, 3], [2, 3, 3]])
    if max_depth is None:
        assert "reached_max_tree_depth" not in stats
    else:
        np.testing.assert_array_equal(
            stats["reached_max_tree_depth"], [[False, False, True], [False, True, True]]
        )
    assert "nested" not in stats and "tuple_stat" not in stats
    np.testing.assert_array_equal(energy, np.arange(6.0).reshape(2, 3))


def test_missing_and_mismatched_statistics(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
) -> None:
    """Empty diagnostics retain sample axes; incompatible diagnostics are rejected."""
    output = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    ).for_output()
    posterior = posterior_factory()
    posterior.get_extra_fields.return_value = {}
    stats = output.to_datatree(posterior=posterior)["sample_stats"]
    assert not stats.data_vars
    assert stats.sizes == {"chain": 2, "draw": 3}
    posterior.get_extra_fields.return_value = {
        "diverging": np.zeros((1, 3), dtype=bool)
    }
    with pytest.raises(ValueError, match="sample_stats, site 'diverging'"):
        output.to_datatree(posterior=posterior)


def test_initialization_validity_and_empty_rows(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    posterior_factory: Callable[..., MCMC],
) -> None:
    """Count-only exports recover delay availability and preserve empty integer rows."""
    from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
    from test.test_helpers import count_process

    model = modeldata_model_factory()
    model.observations["counts"].temporal_pmf_rv = DeterministicPMF(
        "delay", np.array([0.1, 0.2, 0.3, 0.4])
    )
    model.observations["empty"] = count_process(
        "empty",
        DeterministicVariable("empty_rate", 0.1),
        aggregation="daily",
        irregular=True,
    )
    data = prepare_model_data(
        model, {"counts": ObservationData(["2026-01-04"], [1])}, population_size=1000
    )
    output = data.for_output()
    result = output.to_datatree(
        posterior=posterior_factory(),
        predictions={"counts_obs": np.ones((6, 4)), "empty_obs": np.empty((6, 0))},
        include_initialization=True,
    )
    np.testing.assert_array_equal(
        result["predictions"]["counts_obs__valid"].values[0, 0],
        [False, False, False, True],
    )
    assert result["predictions"]["empty_obs"].shape == (2, 3, 0)
    assert result["predictions"]["empty_row"].dtype.kind in "iu"
