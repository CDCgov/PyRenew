"""Check the tutorial snapshot's reporting, weekly periods, and date preparation."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from pyrenew.datasets import load_modeldata_example, load_modeldata_example_metadata
from pyrenew.datasets.datagen_modeldata import generate_modeldata_example
from pyrenew.deterministic import DeterministicVariable
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from test.test_helpers import count_process


def test_snapshot_periods_and_reporting() -> None:
    """Reconcile observed counts to daily truth and independently dated reporting ages."""
    tables = load_modeldata_example()
    metadata = load_modeldata_example_metadata()
    hospital, ed, wastewater, truth = (
        tables[name] for name in ("hospital", "ed", "wastewater", "truth")
    )
    assert metadata["as_of"] == "2026-03-31"
    assert metadata["ed"]["reporting_cutoff_date"] == "2026-03-30"
    for frame in (hospital, ed, wastewater):
        assert frame["as_of"].dtype == pl.Date
        assert frame["as_of"].unique().to_list() == [date(2026, 3, 31)]
    assert hospital["jurisdiction"].unique().to_list() == [metadata["jurisdiction"]]
    assert ed["state_abb"].unique().to_list() == [metadata["jurisdiction"]]
    assert ed["disease"].unique().to_list() == [metadata["disease"]]
    assert ed.height == 89
    assert ed["date"].min() == date(2026, 1, 1)
    assert ed["date"].max() == date(2026, 3, 30)
    assert hospital.height == 13
    assert hospital["weekendingdate"].min() == date(2026, 1, 3)
    assert hospital["weekendingdate"].max() == date(2026, 3, 28)
    assert truth["date"].min() == date(2025, 12, 28)
    assert truth["date"].max() == date(2026, 3, 31)
    for week_end, count in hospital.select(
        "weekendingdate", "hospital_admissions"
    ).iter_rows():
        assert week_end.weekday() == 5
        week = truth.filter(
            pl.col("date").is_between(week_end - timedelta(days=6), week_end)
        )
        assert week.height == 7
        assert count == week["hospital_daily"].sum()

    tail = truth.filter(pl.col("date") >= date(2026, 3, 27))
    np.testing.assert_allclose(tail["ed_reporting_proportion"], [1, 0.9, 0.7, 0.4, 0])
    np.testing.assert_allclose(
        truth["expected_ed_reported"],
        truth["expected_ed_complete"] * truth["ed_reporting_proportion"],
    )
    assert (truth["ed_reported"] <= truth["ed_complete"]).all()
    complete = truth.filter(pl.col("date") <= date(2026, 3, 27))
    assert complete["ed_reported"].equals(complete["ed_complete"])
    assert ed["value"].equals(
        truth.filter(pl.col("date").is_between(date(2026, 1, 1), date(2026, 3, 30)))[
            "ed_reported"
        ]
    )
    sample_dates = wastewater["sample_collect_date"]
    assert (sample_dates.min(), sample_dates.max()) == (
        date(2026, 1, 5),
        date(2026, 3, 27),
    )
    assert sample_dates.n_unique() == wastewater.height == 21
    assert sample_dates.diff().drop_nulls().n_unique() > 1
    assert wastewater["pcr_target_units"].unique().to_list() == ["copies/mL"]
    assert (wastewater["pcr_target_avg_conc"] > 0).all()
    assert np.isfinite(wastewater["pcr_target_avg_conc"].log().to_numpy()).all()


def test_snapshot_modeldata_preparation(
    modeldata_measurement_model: MultiSignalModel,
) -> None:
    """Prepare all three signals and verify omission, masking, and prediction dates."""
    tables = load_modeldata_example()
    metadata = load_modeldata_example_metadata()
    model = modeldata_measurement_model
    measurement = model.observations["measure"]
    measurement.name = "wastewater"
    model.observations = {
        "hospital": count_process(
            "hospital",
            DeterministicVariable("hospital_rate", 0.01),
            aggregation="weekly",
        ),
        "ed": count_process(
            "ed",
            DeterministicVariable("ed_rate", 0.05),
            aggregation="daily",
            reporting=metadata["ed"]["reporting_delay_pmf"],
        ),
        "wastewater": measurement,
    }
    observations = {
        "hospital": ObservationData(
            tables["hospital"]["weekendingdate"],
            tables["hospital"]["hospital_admissions"],
        ),
        "ed": ObservationData(
            tables["ed"]["date"],
            tables["ed"]["value"],
            reporting_cutoff_date="2026-03-30",
        ),
        "wastewater": ObservationData(
            tables["wastewater"]["sample_collect_date"],
            tables["wastewater"]["pcr_target_avg_conc"].log(),
            subpopulations=tables["wastewater"]["wwtp_name"],
            sensors=tables["wastewater"]["lab_id"],
        ),
    }
    populations = SubpopulationData(metadata["subpopulations"])
    data = prepare_model_data(model, observations, subpopulations=populations)
    assert (data.training_start, data.training_end) == (
        date(2025, 12, 28),
        date(2026, 3, 30),
    )
    assert data.model_kwargs["n_days_post_init"] == 93
    assert data.model_kwargs["ed"]["right_truncation_offset"] == 0
    assert data.aligned_observations["used_in_likelihood"].sum() == 13 + 89 + 21
    last_week = data.aligned_observations.filter(
        (pl.col("observation") == "hospital")
        & (pl.col("period_end") == date(2026, 3, 28))
    )
    assert last_week.height == 1
    assert last_week["value"].item() == tables["hospital"]["hospital_admissions"][-1]
    assert last_week["used_in_likelihood"].item()

    request = data.for_prediction(end_date="2026-04-11")
    assert request.model_kwargs["ed"]["right_truncation_offset"] is None
    hospital_targets = request.output_rows.filter(
        (pl.col("observation") == "hospital") & (pl.col("quantity") == "predicted")
    )["period_end"].to_list()
    assert hospital_targets[-2:] == [date(2026, 4, 4), date(2026, 4, 11)]
    assert date(2026, 3, 28) in hospital_targets

    observations["ed"] = ObservationData(
        tables["ed"]["date"][:-2],
        tables["ed"]["value"][:-2],
        reporting_cutoff_date="2026-03-30",
    )
    omitted = prepare_model_data(model, observations, subpopulations=populations)
    assert omitted.training_end == date(2026, 3, 28)
    assert omitted.model_kwargs["ed"]["right_truncation_offset"] == 2
    observations["ed"] = ObservationData(
        tables["ed"]["date"],
        tables["ed"]["value"].to_list()[:-2] + [None, None],
        reporting_cutoff_date="2026-03-30",
    )
    masked = prepare_model_data(model, observations, subpopulations=populations)
    assert masked.training_end == data.training_end
    assert masked.aligned_observations["used_in_likelihood"].sum() == 13 + 87 + 21


def test_regenerate_example(tmp_path: Path) -> None:
    """Reproduce the bundled observations and simulation metadata with the default seed."""
    generate_modeldata_example(tmp_path)
    tables = load_modeldata_example()
    for name, filename in {
        "hospital": "weekly_hospital_admissions.csv",
        "ed": "daily_ed_visits.csv",
        "wastewater": "wastewater.csv",
        "truth": "daily_truth.csv",
    }.items():
        assert_frame_equal(
            tables[name],
            pl.read_csv(tmp_path / filename, try_parse_dates=True),
        )
    assert (
        json.loads((tmp_path / "metadata.json").read_text())
        == load_modeldata_example_metadata()
    )
