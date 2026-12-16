"""Prepared dates, arguments, and labels remain consistent after caller edits."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from datetime import date

import jax
import numpy as np
import polars as pl
import pytest

from pyrenew.deterministic import DeterministicPMF
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize(
    "setting,value",
    [
        ("name", "changed"),
        ("reporting_schedule", "irregular"),
        ("aggregation", "daily"),
        ("start_dow", 3),
        ("right_truncation_rv", None),
        ("temporal_pmf_rv", DeterministicPMF("changed_delay", np.ones(5) / 5)),
    ],
)
def test_observation_settings_are_retained(
    modeldata_model_factory: Callable[..., MultiSignalModel],
    weekly: bool,
    irregular: bool,
    setting: str,
    value: object,
) -> None:
    """Later model edits cannot change prepared calendars, names, or arguments."""
    model = modeldata_model_factory(weekly=weekly, irregular=irregular, reporting=True)
    data = prepare_model_data(
        model,
        {
            "counts": ObservationData(
                ["2026-01-10"], [1], reporting_cutoff_date="2026-01-11"
            )
        },
        population_size=1000,
    )
    first = data.prepare_prediction(end_date="2026-01-24")
    setattr(model.observations["counts"], setting, value)
    second = data.prepare_prediction(end_date="2026-01-24")
    assert first.return_sites == second.return_sites
    assert first.output_rows.equals(second.output_rows)
    assert first._prediction_site_coordinates == second._prediction_site_coordinates
    assert jax.tree.structure(first.model_kwargs) == jax.tree.structure(
        second.model_kwargs
    )
    for left, right in zip(
        jax.tree.leaves(first.model_kwargs), jax.tree.leaves(second.model_kwargs)
    ):
        np.testing.assert_array_equal(left, right)


def test_prepared_metadata_and_public_copies(
    modeldata_model_factory: Callable[..., MultiSignalModel],
) -> None:
    """Public edits cannot alter stored arguments, dates, labels, or tables."""
    data = prepare_model_data(
        modeldata_model_factory(),
        {"counts": ObservationData(["2026-01-04"], [1])},
        population_size=1000,
    )
    output = data.prepare_prediction(end_date="2026-01-05")
    for prepared in (data, output):
        with pytest.raises(FrozenInstanceError):
            prepared.training_start = date(2000, 1, 1)
        with pytest.raises(FrozenInstanceError):
            prepared.population_size = 2000
        with pytest.raises(FrozenInstanceError):
            prepared.model_kwargs = {}
        arguments = prepared.model_kwargs
        arguments["counts"].clear()
        arguments["obs_start_date"] = date(2000, 1, 1)
        arguments["population_size"] = 2000
        assert prepared.population_size == 1000
        assert prepared.model_kwargs["population_size"] == 1000
        assert "obs" in prepared.model_kwargs["counts"]
        assert prepared.model_kwargs["obs_start_date"] == date(2026, 1, 4)
        labels = prepared.sensor_labels
        labels["counts"] = ("changed",)
        assert prepared.sensor_labels["counts"] == ()
        with pytest.raises(TypeError):
            prepared._model_kwargs["counts"]["obs"] = None
    later_output = data.prepare_prediction(end_date="2026-01-06")
    assert later_output.population_size == 1000
    assert later_output.model_kwargs["population_size"] == 1000
    first = data.model_kwargs["counts"]["obs"]
    assert first is data.model_kwargs["counts"]["obs"]
    table = data.aligned_observations
    table[0, "value"] = 99.0
    assert data.aligned_observations[0, "value"] is None
    rows = output.output_rows
    rows.replace_column(0, pl.Series("observation", ["changed"] * rows.height))
    assert output.output_rows["observation"].unique().to_list() == ["counts"]
    assert output._observed_values is data._observed_values
    with pytest.raises(ValueError, match="read-only"):
        output._observed_values["counts_obs"][0] = 99


def test_measurement_arguments_and_labels_are_isolated(
    modeldata_measurement_model: MultiSignalModel,
) -> None:
    """Sensor mappings and prediction rows survive model and caller edits."""
    model = modeldata_measurement_model
    data = prepare_model_data(
        model,
        {
            "measure": ObservationData(
                ["2026-01-04"], [-1.0], subpopulations=["A"], sensors=["Sensor"]
            )
        },
        population_size=1000,
        subpopulations=SubpopulationData([("A", 0.4), ("B", 0.6)]),
    )
    first = data.prepare_prediction(end_date="2026-01-05")
    data.sensor_labels["measure"] = ("changed",)
    model.observations["measure"].name = "changed"
    model.observations.clear()
    second = data.prepare_prediction(end_date="2026-01-05")
    assert first.sensor_labels == second.sensor_labels
    assert first._prediction_site_coordinates == second._prediction_site_coordinates
    assert first.output_rows.equals(second.output_rows)
    first.model_kwargs["measure"]["n_sensors"] = 99
    assert first.model_kwargs["measure"]["n_sensors"] == 1
