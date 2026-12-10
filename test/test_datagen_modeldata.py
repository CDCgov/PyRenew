"""Check the tutorial data generator against independently calculated examples."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

import pyrenew.datasets.datagen_modeldata as datagen


def test_infection_wave_amplitudes_and_widths() -> None:
    """Evaluate two waves at their centers and at known distances from them."""
    waves = datagen._infection_waves(
        np.array([-2.0, 0.0, 2.0]), [(2.0, 0.0, 1.0), (3.0, -2.0, 2.0)]
    )
    np.testing.assert_allclose(
        waves,
        [
            [2 / np.e**2, 2, 2 / np.e**2],
            [3, 3 / np.sqrt(np.e), 3 / np.e**2],
        ],
    )


def test_generate_observations_with_known_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check delays, reporting ages, weekly sums, and concentration units.

    Parameters
    ----------
    tmp_path
        Directory for the generated observation files.
    monkeypatch
        Fixture for supplying a small calendar and controlled random draws.
    """
    settings = {
        "START": date(2026, 1, 4),
        "FIRST_WEEK_START": date(2026, 1, 4),
        "AS_OF": date(2026, 1, 19),
        "ED_CUTOFF": date(2026, 1, 17),
        "HOSPITAL_END": date(2026, 1, 17),
        "SAMPLE_DATES": [date(2026, 1, 4), date(2026, 1, 12), date(2026, 1, 19)],
        "INFECTION_BASELINE": 1000.0,
        "ED_DELAY": np.array([0.0, 1.0]),
        "HOSPITAL_DELAY": np.array([1.0]),
        "SHEDDING_PMF": np.array([0.0, 0.5, 0.5]),
        "ED_RATE": 0.1,
        "HOSPITAL_RATE": 0.01,
        "ED_DOW": np.arange(1.0, 8.0),
        "ED_CONCENTRATION": 20.0,
        "HOSPITAL_CONCENTRATION": 10.0,
        "REPORTING_PMF": np.array([0.4, 0.3, 0.2, 0.1]),
        "POPULATION": 1000,
        "GENOME_COPIES_PER_INFECTION": 100.0,
        "ML_PER_PERSON_PER_DAY": 10.0,
    }
    for name, value in settings.items():
        monkeypatch.setattr(datagen, name, value)
    # Infections rise by 100 per day, from 800 on Jan 2 to 2500 on Jan 19.
    waves = Mock(return_value=[np.arange(-200.0, 1600.0, 100.0)])
    monkeypatch.setattr(datagen, "_infection_waves", waves)
    rng = Mock(spec=np.random.Generator)
    rng.negative_binomial.side_effect = [np.full(16, 100), np.arange(1, 17)]
    rng.binomial.return_value = np.array([100] * 11 + [90, 70, 40, 0, 0])
    rng.normal.return_value = np.log([1.0, 2.0, 0.5])
    random_generator = Mock(return_value=rng)
    monkeypatch.setattr(datagen.np.random, "default_rng", random_generator)

    datagen.generate_modeldata_example(tmp_path, seed=17)

    random_generator.assert_called_once_with(17)
    waves.assert_called_once()
    np.testing.assert_array_equal(waves.call_args.args[0], np.arange(-2, 16))
    ed_mean = np.array(
        [
            630,
            100,
            220,
            360,
            520,
            700,
            900,
            1120,
            170,
            360,
            570,
            800,
            1050,
            1320,
            1610,
            240,
        ]
    )
    assert rng.negative_binomial.call_count == 2
    ed_draw, hospital_draw = rng.negative_binomial.call_args_list
    assert ed_draw.args[0] == 20
    np.testing.assert_allclose(ed_draw.args[1], 20 / (20 + ed_mean))
    assert hospital_draw.args[0] == 10
    np.testing.assert_allclose(hospital_draw.args[1], 10 / (10 + np.arange(10, 26)))
    rng.binomial.assert_called_once()
    np.testing.assert_array_equal(rng.binomial.call_args.args[0], np.full(16, 100))
    np.testing.assert_allclose(
        rng.binomial.call_args.args[1], [1.0] * 11 + [0.9, 0.7, 0.4, 0.0, 0.0]
    )
    rng.normal.assert_called_once_with(0.0, 0.25, 3)

    ed = pl.read_csv(tmp_path / "daily_ed_visits.csv", try_parse_dates=True)
    assert ed["date"].to_list() == [date(2026, 1, day) for day in range(4, 18)]
    assert ed["value"].to_list() == [100] * 11 + [90, 70, 40]
    assert ed["as_of"].unique().to_list() == [date(2026, 1, 19)]

    hospital = pl.read_csv(
        tmp_path / "weekly_hospital_admissions.csv", try_parse_dates=True
    )
    assert hospital["weekendingdate"].to_list() == [
        date(2026, 1, 10),
        date(2026, 1, 17),
    ]
    assert hospital["hospital_admissions"].to_list() == [28, 77]

    wastewater = pl.read_csv(tmp_path / "wastewater.csv", try_parse_dates=True)
    assert wastewater["sample_collect_date"].to_list() == [
        date(2026, 1, 4),
        date(2026, 1, 12),
        date(2026, 1, 19),
    ]
    np.testing.assert_allclose(wastewater["pcr_target_avg_conc"], [8.5, 33.0, 11.75])
