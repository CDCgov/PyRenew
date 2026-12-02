"""Prediction dates, independent requests, and predictive-array selections."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from test.test_modeldata_prepare import make_model


@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("subpop", [False, True])
def test_count_requests(irregular: bool, subpop: bool) -> None:
    """Keep supplied missing targets and forecast every population on the calendar."""
    model = make_model(subpop=subpop, weekly=True, irregular=irregular)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10"], [None], subpopulations=["A"] if subpop else None
            )
        },
        training_start="2026-01-04",
        training_end="2026-01-14",
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    request = data.for_prediction(end_date="2026-01-24")
    assert request.model_kwargs["counts"]["obs"] is None
    assert request.return_sites == ("counts_predicted", "counts_obs")
    ends = request.output_rows.filter(pl.col("quantity") == "observed")[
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
    assert data.for_prediction(end_date="2026-01-16").output_rows.height == 2
    assert data.for_prediction(end_date="2026-01-14").output_rows.height == 2
    with pytest.raises(ValueError):
        data.for_prediction(end_date="2026-01-13")


def test_request_snapshots_and_reporting() -> None:
    """Changing exposed fitting arguments cannot change subsequent predictions."""
    model = make_model(reporting=True, irregular=True)
    supplied = ObservationData(
        ["2026-01-04"], [None], reporting_cutoff_date="2026-01-05"
    )
    data = prepare_model_data(
        model,
        {"counts": supplied},
        training_start="2026-01-04",
        training_end="2026-01-05",
    )
    first = data.for_prediction(end_date="2026-01-06")
    assert first.model_kwargs["counts"]["right_truncation_offset"] is None
    supplied.dates = ()
    data.model_kwargs["counts"].clear()
    data.model_kwargs["obs_start_date"] = date(2000, 1, 1)
    data.sensor_labels.clear()
    second = data.for_prediction(end_date="2026-01-07")
    assert first.output_rows.height == 4
    assert second.output_rows.height == 6
    assert first.model_kwargs["n_days_post_init"] == 3
    assert second.model_kwargs["obs_start_date"] == date(2026, 1, 4)


@pytest.mark.parametrize("subpop", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_fabricated_count_samples(subpop: bool, irregular: bool) -> None:
    """Distinct array values independently identify each selected position."""
    model = make_model(subpop=subpop, irregular=irregular)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-05", "2026-01-04"],
                [None, 1],
                subpopulations=["A", "B"] if subpop else None,
            )
        },
        training_start="2026-01-04",
        training_end="2026-01-05",
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]) if subpop else None,
    )
    request = data.for_prediction(end_date="2026-01-06")
    shape = (2, 6, 2) if subpop else (2, 6)
    predicted = np.arange(np.prod(shape)).reshape(shape) + 0.25
    observed = (
        np.arange(2 * (4 if subpop else 3)).reshape(2, -1) + 100
        if irregular
        else np.floor(predicted) + 100
    )
    frame = request.to_frame(
        {"counts_predicted": predicted, "counts_obs": observed, "extra": np.zeros(9)}
    )
    for draw in [0, 1]:
        pred = (
            [
                predicted[draw, 3, 0],
                predicted[draw, 4, 1],
                predicted[draw, 5, 0],
                predicted[draw, 5, 1],
            ]
            if subpop
            else predicted[draw, 3:].tolist()
        )
        obs = (
            observed[draw].tolist()
            if irregular
            else (
                [
                    observed[draw, 3, 0],
                    observed[draw, 4, 1],
                    observed[draw, 5, 0],
                    observed[draw, 5, 1],
                ]
                if subpop
                else observed[draw, 3:].tolist()
            )
        )
        assert frame.filter(pl.col("draw") == draw)["value"].to_list() == [
            v for pair in zip(pred, obs) for v in pair
        ]
    request.output_rows = pl.DataFrame()
    assert request.to_frame(
        {"counts_predicted": predicted, "counts_obs": observed}
    ).equals(frame)


def test_output_errors_empty_and_zero_draws() -> None:
    """Validate sites and shapes even for empty results and ignore unselected NaNs."""
    model = make_model()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-04"], [None])},
        training_start="2026-01-04",
        training_end="2026-01-04",
    )
    request = data.for_prediction(end_date="2026-01-04")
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
    no_targets = prepare_model_data(
        model, {}, training_start="2026-01-04", training_end="2026-01-04"
    ).for_prediction(end_date="2026-01-04")
    assert no_targets.to_frame(arrays).schema == empty.schema
    with pytest.raises(ValueError, match="Missing"):
        no_targets.to_frame({})


def test_measurement_requests_and_samples() -> None:
    """Forecast established pairs and share one underlying signal across sensors."""
    from test.test_modeldata_prepare import measurement_model

    model = measurement_model()
    data = prepare_model_data(
        model,
        {
            "measure": ObservationData(
                ["2026-01-04", "2026-01-04", "2026-01-05", "2026-01-03"],
                [-1.0, None, -0.5, 1.0],
                subpopulations=["A", "A", "B", "B"],
                sensors=["Shared", "New", "Shared", "Excluded"],
            )
        },
        training_start="2026-01-04",
        training_end="2026-01-05",
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    request = data.for_prediction(end_date="2026-01-06")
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
    assert values.filter(pl.col("quantity") == "predicted")["sensor"].null_count() == 4
    assert (
        request.output_rows.filter(
            (pl.col("observation") == "measure")
            & (pl.col("period_end") == date(2026, 1, 6))
        ).height
        == 5
    )
    data.sensor_labels["measure"] = ("Changed",)
    assert data.for_prediction(end_date="2026-01-07").sensor_labels["measure"] == (
        "New",
        "Shared",
    )
    with pytest.raises(ValueError, match="draw count"):
        request.to_frame({**arrays, "measure_obs": arrays["measure_obs"][:1]})
