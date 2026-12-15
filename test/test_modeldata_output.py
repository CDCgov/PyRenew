"""Model output dates, independent requests, and predictive-array selections."""

from collections.abc import Callable
from datetime import date

import numpy as np
import numpyro
import polars as pl
import pytest

from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import (
    ModelOutputData,
    ObservationData,
    SubpopulationData,
    prepare_model_data,
)


@pytest.mark.parametrize("population_size", [1000, 1234.5])
def test_output_population_size(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    population_size: float,
) -> None:
    """Default and extended predictions retain the fitting population size."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=population_size,
    )
    for output in (
        data.for_output(),
        data.for_output(end_date=None),
        data.for_output(end_date="2026-01-11"),
    ):
        assert output.population_size == population_size
        assert type(output.population_size) is type(population_size)
        assert output.model_kwargs["population_size"] == population_size
        assert type(output.model_kwargs["population_size"]) is type(population_size)


@pytest.mark.parametrize(
    "end_date,error,message",
    [(123, TypeError, "unsupported date"), ("2026-02-30", ValueError, "invalid date")],
)
def test_invalid_prediction_end_dates(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    end_date: object,
    error: type[Exception],
    message: str,
) -> None:
    """Invalid prediction dates retain their error type and identify end_date."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    )
    with pytest.raises(error, match=f"end_date: {message}"):
        data.for_output(end_date=end_date)


@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("subpop", [False, True])
def test_count_requests(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    irregular: bool,
    subpop: bool,
) -> None:
    """Keep supplied missing targets and forecast every population on the calendar."""
    model = modeldata_model_factory(subpop=subpop, weekly=True, irregular=irregular)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10"], [None], subpopulations=["A"] if subpop else None
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    request = data.for_output(end_date="2026-01-24")
    assert request.model_kwargs["counts"]["obs"] is None
    assert {"counts_predicted", "counts_obs", "latent_infections"} <= set(
        request.return_sites
    )
    ends = request.output_rows.filter(pl.col("quantity") == "posterior_predictive")[
        "period_end"
    ].to_list()
    assert ends == [date(2026, 1, 10)] + [
        date(2026, 1, day) for day in [17, 24] for _ in range(2 if subpop else 1)
    ]
    validation_kwargs = request.model_kwargs
    validation_kwargs.pop("population_size")
    model.validate_data(**validation_kwargs)
    if irregular:
        np.testing.assert_array_equal(
            request.model_kwargs["counts"]["period_end_times"],
            [9] + [day for day in [16, 23] for _ in range(2 if subpop else 1)],
        )
    assert data.for_output(end_date="2026-01-16").output_rows.height == 2
    assert data.for_output(end_date="2026-01-10").output_rows.height == 2
    for fitted_request in (data.for_output(), data.for_output(end_date=None)):
        assert isinstance(fitted_request, ModelOutputData)
        assert fitted_request.end_date == data.training_end
        assert fitted_request.daily_dates == data.daily_dates
        assert fitted_request.output_rows.height == 2
        assert fitted_request.model_kwargs["n_days_post_init"] == 7
        assert fitted_request.model_kwargs["counts"]["obs"] is None
        assert fitted_request._fitted_site_coordinates == data._site_coordinates
        assert (
            fitted_request._prediction_site_coordinates["latent_infections"]
            == data._site_coordinates["latent_infections"]
        )
    with pytest.raises(ValueError):
        data.for_output(end_date="2026-01-09")


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_prediction_disables_reporting_adjustment(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    weekly: bool,
    subpop: bool,
    irregular: bool,
) -> None:
    """Predict fully reported counts for fitted dates and forecasts after a cutoff."""
    model = modeldata_model_factory(
        weekly=weekly, subpop=subpop, irregular=irregular, reporting=True
    )
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10"],
                [0],
                subpopulations=["A"] if subpop else None,
                reporting_cutoff_date="2026-01-03",
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)]) if subpop else None,
    )
    assert data.model_kwargs["counts"]["right_truncation_offset"] == -7
    assert not data.aligned_observations["used_in_likelihood"].any()
    supplied = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert supplied["value"].to_list() == [0]
    request = data.for_output(end_date="2026-01-17")
    assert request.model_kwargs["counts"]["right_truncation_offset"] is None
    assert request.model_kwargs["counts"]["obs"] is None
    validation_kwargs = request.model_kwargs
    validation_kwargs.pop("population_size")
    model.validate_data(**validation_kwargs)
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(**request.model_kwargs)
    assert "counts_prop_already_reported" not in trace
    latent_site = "latent_infections_by_subpop" if subpop else "latent_infections"
    expected = 0.1 * np.asarray(trace[latent_site]["value"])
    if weekly:
        np.testing.assert_allclose(trace["counts_predicted_daily"]["value"], expected)
        expected = expected[3:].reshape((2, 7) + expected.shape[1:]).sum(axis=1)
    np.testing.assert_allclose(trace["counts_predicted"]["value"], expected)
    assert np.all(expected > 0)
    assert request.output_rows["period_end"].min() == date(2026, 1, 10)
    assert request.output_rows["period_end"].max() == date(2026, 1, 17)


def test_request_snapshots_and_reporting(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Changing exposed fitting arguments cannot change subsequent predictions."""
    model = modeldata_model_factory(reporting=True, irregular=True)
    supplied = ObservationData(
        ["2026-01-04"], [None], reporting_cutoff_date="2026-01-05"
    )
    data = prepare_model_data(
        model,
        {"counts": supplied},
        population_size=1000,
    )
    first = data.for_output(end_date="2026-01-06")
    assert first.model_kwargs["counts"]["right_truncation_offset"] is None
    data.model_kwargs["counts"].clear()
    data.model_kwargs["obs_start_date"] = date(2000, 1, 1)
    data.sensor_labels.clear()
    second = data.for_output(end_date="2026-01-07")
    assert first.output_rows.height == 6
    assert second.output_rows.height == 8
    assert first.model_kwargs["n_days_post_init"] == 3
    assert second.model_kwargs["obs_start_date"] == date(2026, 1, 4)


def test_measurement_requests(
    modeldata_measurement_model: MultiSignalModel,
) -> None:
    """Forecast established pairs and share one underlying signal across sensors."""
    model = modeldata_measurement_model
    data = prepare_model_data(
        model,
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
    request = data.for_output(end_date="2026-01-06")
    args = request.model_kwargs["measure"]
    np.testing.assert_array_equal(args["times"], [3, 3, 4, 5, 5, 5])
    np.testing.assert_array_equal(args["subpop_indices"], [0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(args["sensor_indices"], [0, 1, 1, 0, 1, 1])
    assert args["obs"] is None and args["n_sensors"] == 2
    assert request.sensor_labels["measure"] == ("New", "Shared")
    validation_kwargs = request.model_kwargs
    validation_kwargs.pop("population_size")
    model.validate_data(**validation_kwargs)
    assert (
        request.output_rows.filter(
            (pl.col("observation") == "measure")
            & (pl.col("period_end") == date(2026, 1, 6))
        ).height
        == 5
    )
    data.sensor_labels["measure"] = ("Changed",)
    assert data.for_output(end_date="2026-01-07").sensor_labels["measure"] == (
        "New",
        "Shared",
    )
