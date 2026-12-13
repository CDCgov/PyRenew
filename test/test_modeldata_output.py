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
        modeldata_model_factory(), {"counts": ObservationData(["2026-01-04"], [1])}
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
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    request = data.for_output(end_date="2026-01-24")
    assert request.model_kwargs["counts"]["obs"] is None
    assert request.return_sites == ("counts_predicted", "counts_obs")
    ends = request.output_rows.filter(pl.col("quantity") == "posterior_predictive")[
        "period_end"
    ].to_list()
    assert ends == [date(2026, 1, 10)] + [
        date(2026, 1, day) for day in [17, 24] for _ in range(2 if subpop else 1)
    ]
    model.validate_data(**request.model_kwargs)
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
        assert fitted_request._prediction_site_coordinates == data._site_coordinates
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
        subpopulations=SubpopulationData([("A", 0.6), ("B", 0.4)]) if subpop else None,
    )
    assert data.model_kwargs["counts"]["right_truncation_offset"] == -7
    assert not data.aligned_observations["used_in_likelihood"].any()
    supplied = data.aligned_observations.filter(pl.col("source_row").is_not_null())
    assert supplied["value"].to_list() == [0]
    request = data.for_output(end_date="2026-01-17")
    assert request.model_kwargs["counts"]["right_truncation_offset"] is None
    assert request.model_kwargs["counts"]["obs"] is None
    model.validate_data(**request.model_kwargs)
    with numpyro.handlers.seed(rng_seed=1), numpyro.handlers.trace() as trace:
        model.sample(population_size=1000, **request.model_kwargs)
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


@pytest.mark.parametrize(
    "subpop,irregular,predicted_shape,observed_shape,expected",
    [
        (
            False,
            False,
            (2, 6),
            (2, 6),
            [
                [3.25, 103, 4.25, 104, 5.25, 105],
                [9.25, 109, 10.25, 110, 11.25, 111],
            ],
        ),
        (
            False,
            True,
            (2, 6),
            (2, 3),
            [
                [3.25, 100, 4.25, 101, 5.25, 102],
                [9.25, 103, 10.25, 104, 11.25, 105],
            ],
        ),
        (
            True,
            False,
            (2, 6, 2),
            (2, 6, 2),
            [
                [6.25, 106, 9.25, 109, 10.25, 110, 11.25, 111],
                [18.25, 118, 21.25, 121, 22.25, 122, 23.25, 123],
            ],
        ),
        (
            True,
            True,
            (2, 6, 2),
            (2, 4),
            [
                [6.25, 100, 9.25, 101, 10.25, 102, 11.25, 103],
                [18.25, 104, 21.25, 105, 22.25, 106, 23.25, 107],
            ],
        ),
    ],
    ids=[
        "population-dense",
        "population-sparse",
        "subpopulation-dense",
        "subpopulation-sparse",
    ],
)
def test_fabricated_count_samples(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    subpop: bool,
    irregular: bool,
    predicted_shape: tuple[int, ...],
    observed_shape: tuple[int, ...],
    expected: list[list[float]],
) -> None:
    """Distinct values identify each selected position and preserve draw order."""
    data = prepare_model_data(
        modeldata_model_factory(subpop=subpop, irregular=irregular),
        {
            "counts": ObservationData(
                ["2026-01-05", "2026-01-04"],
                [None, 1],
                subpopulations=["A", "B"] if subpop else None,
            )
        },
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    request = data.for_output(end_date="2026-01-06")
    predicted = np.arange(np.prod(predicted_shape)).reshape(predicted_shape) + 0.25
    observed = np.arange(np.prod(observed_shape)).reshape(observed_shape) + 100
    frame = request.to_frame(
        {"counts_predicted": predicted, "counts_obs": observed, "extra": np.zeros(9)}
    )
    assert frame["value"].to_list() == np.asarray(expected).ravel().tolist()
    assert frame["draw"].to_list() == [0] * len(expected[0]) + [1] * len(expected[1])
    assert frame["quantity"].to_list() == ["expected", "posterior_predictive"] * (
        frame.height // 2
    )
    assert request.output_rows["quantity"].to_list() == [
        "expected",
        "posterior_predictive",
    ] * (request.output_rows.height // 2)


def test_output_snapshot(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Editing the exposed target table does not change sample labeling."""
    data = prepare_model_data(
        modeldata_model_factory(), {"counts": ObservationData(["2026-01-04"], [1])}
    )
    request = data.for_output(end_date="2026-01-04")
    samples = {"counts_predicted": np.ones((1, 4)), "counts_obs": np.ones((1, 4))}
    expected = request.to_frame(samples)
    request.output_rows = pl.DataFrame()
    assert request.to_frame(samples).equals(expected)


def test_output_errors_empty_and_zero_draws(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Validate sites and shapes even for empty results and ignore unselected NaNs."""
    model = modeldata_model_factory()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-04"], [None])},
    )
    request = data.for_output(end_date="2026-01-04")
    arrays = {
        "counts_predicted": np.array([[np.nan, np.nan, np.nan, 1.5]]),
        "counts_obs": np.array([[0.0, 0.0, 0.0, 2.0]]),
    }
    assert request.to_frame(arrays).height == 2
    for updates in [
        {"counts_obs": np.ones((2, 4))},
        {"counts_obs": np.ones((1, 1, 4))},
        {"counts_obs": np.array([[0.0, 0.0, 0.0, -1.0]])},
        {"counts_obs": np.array([[0.0, 0.0, 0.0, 0.5]])},
        {"counts_predicted": np.full((1, 4), np.inf)},
    ]:
        with pytest.raises(ValueError):
            request.to_frame({**arrays, **updates})
    with pytest.raises(ValueError, match="Missing"):
        request.to_frame({})
    empty = request.to_frame({key: value[:0] for key, value in arrays.items()})
    assert empty.height == 0 and empty.schema["draw"] == pl.Int64


def test_measurement_requests_and_samples(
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
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    request = data.for_output(end_date="2026-01-06")
    args = request.model_kwargs["measure"]
    np.testing.assert_array_equal(args["times"], [3, 3, 4, 5, 5, 5])
    np.testing.assert_array_equal(args["subpop_indices"], [0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(args["sensor_indices"], [0, 1, 1, 0, 1, 1])
    assert args["obs"] is None and args["n_sensors"] == 2
    assert request.sensor_labels["measure"] == ("New", "Shared")
    model.validate_data(**request.model_kwargs)
    arrays = {
        "counts_predicted": np.zeros((2, 6, 2)),
        "counts_obs": np.zeros((2, 6, 2)),
        "measure_predicted": np.arange(24).reshape(2, 6, 2) - 30.0,
        "measure_obs": np.arange(12).reshape(2, 6) - 20.0,
    }
    frame = request.to_frame(arrays)
    values = frame.filter((pl.col("observation") == "measure") & (pl.col("draw") == 0))
    assert values["value"].to_list() == [
        -24.0,
        -20.0,
        -19.0,
        -21.0,
        -18.0,
        -20.0,
        -17.0,
        -16.0,
        -19.0,
        -15.0,
    ]
    assert values.filter(pl.col("quantity") == "expected")["sensor"].null_count() == 4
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
    with pytest.raises(ValueError, match="draw count"):
        request.to_frame({**arrays, "measure_obs": arrays["measure_obs"][:1]})
