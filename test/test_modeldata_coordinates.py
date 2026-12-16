"""Check temporal coordinates against sampled daily and period trajectories."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from datetime import date

import numpy as np
import numpyro
import pytest
from numpy.typing import NDArray

from pyrenew.deterministic import DeterministicVariable
from pyrenew.latent import (
    MobilitySubpopulationInfections,
    PopulationInfections,
    RandomWalk,
    StepwiseTemporalProcess,
    SubpopulationInfections,
    TemporalProcess,
    WeeklyTemporalProcess,
)
from pyrenew.latent.temporal_processes import Parameterization, _period_outputs
from pyrenew.model import MultiSignalModel
from pyrenew.modeldata import ObservationData, SubpopulationData, prepare_model_data
from pyrenew.modeldata.coordinates import _SiteCoordinates
from test.test_helpers import count_process, latent_builder


def _process(
    cadence: str, parameterization: Parameterization, name: str
) -> TemporalProcess:
    """Build a daily, weekly, stepwise, or nested random walk for alignment tests.

    Returns
    -------
    TemporalProcess
        Process with a distinct scale name and the requested cadence.
    """
    process = RandomWalk(
        DeterministicVariable(f"{name}_sd", 0.05), parameterization=parameterization
    )
    if cadence == "weekly":
        return WeeklyTemporalProcess(process, start_dow=6)
    if cadence == "stepwise":
        return StepwiseTemporalProcess(process, step_size=4)
    if cadence == "nested":
        return WeeklyTemporalProcess(
            StepwiseTemporalProcess(process, step_size=2), start_dow=6
        )
    return process


def _model(
    kind: str, cadence: str, parameterization: Parameterization
) -> MultiSignalModel:
    """Build a small model with independently varying baseline and deviation cadences.

    Returns
    -------
    MultiSignalModel
        Builder-created model with three initialization days and daily counts.
    """
    baseline = _process(cadence, parameterization, "baseline")
    if kind == "population":
        builder = latent_builder(PopulationInfections, single_rt_process=baseline)
    else:
        deviation_cadence = "weekly" if cadence == "stepwise" else "stepwise"
        settings: dict[str, object] = {
            "baseline_rt_process": baseline,
            "subpop_rt_deviation_process": _process(
                deviation_cadence, parameterization, "deviation"
            ),
        }
        if kind == "mobility":
            settings["mobility_matrix_rv"] = DeterministicVariable(
                "mobility", np.array([[0.8, 0.1], [0.2, 0.9]])
            )
        builder = latent_builder(
            MobilitySubpopulationInfections
            if kind == "mobility"
            else SubpopulationInfections,
            **settings,
        )
    builder.add_observation(
        count_process("counts", DeterministicVariable("rate", 0.1), aggregation="daily")
    )
    return builder.build()


def _sample(model: MultiSignalModel, kwargs: dict[str, object]) -> dict[str, NDArray]:
    """Collect sampled values without fitting the model.

    Returns
    -------
    dict[str, numpy.ndarray]
        Trace values indexed by their recorded site names.
    """
    with numpyro.handlers.seed(rng_seed=14), numpyro.handlers.trace() as trace:
        model.sample(**kwargs)
    return {name: np.asarray(site["value"]) for name, site in trace.items()}


def _expand_by_dates(
    values: NDArray, coordinates: _SiteCoordinates, dates: tuple[date, ...]
) -> NDArray:
    """Select each day's period value from its labeled start and end dates.

    Returns
    -------
    numpy.ndarray
        Daily values obtained from the labeled periods.
    """
    starts = coordinates.auxiliary_coordinates[0][2]
    ends = coordinates.coordinates[0]
    indices = []
    for day in dates:
        matches = [
            i for i, (start, end) in enumerate(zip(starts, ends)) if start <= day <= end
        ]
        assert len(matches) == 1
        indices.append(matches[0])
    return values[indices]


@pytest.mark.parametrize("kind", ["population", "subpopulation", "mobility"])
@pytest.mark.parametrize("cadence", ["daily", "weekly", "stepwise"])
@pytest.mark.parametrize("parameterization", ["innovation", "state"])
def test_coordinates_match_execution(
    kind: str, cadence: str, parameterization: Parameterization
) -> None:
    """Dates reproduce sampled trajectories through initialization and partial periods."""
    model = _model(kind, cadence, parameterization)
    populations = (
        None if kind == "population" else SubpopulationData([("B", 0.7), ("A", 0.3)])
    )
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-08", "2026-01-16"], [1, 2])},
        population_size=10000,
        subpopulations=populations,
    )
    prediction = data.prepare_prediction(end_date="2026-01-25")
    fitted_values = _sample(model, data.model_kwargs)
    prediction_values = _sample(model, prediction.model_kwargs)
    prefix = model.latent.name
    population_labels = (0,) if populations is None else ("B", "A")
    for coordinates, values, daily in (
        (data._site_coordinates, fitted_values, data.daily_dates),
        (
            prediction._prediction_site_coordinates,
            prediction_values,
            prediction.daily_dates,
        ),
    ):
        assert daily[0] == date(2026, 1, 5)
        assert coordinates["latent_infections"].coordinates == (daily,)
        assert coordinates["latent_infections_by_subpop"].coordinates == (
            daily,
            population_labels,
        )
        assert coordinates[f"{prefix}::infections_aggregate"].dimensions == ("date",)
        np.testing.assert_allclose(
            values["latent_infections"],
            10000 * values[f"{prefix}::infections_aggregate"],
        )
        init_site = "I0_init" if kind == "population" else "I0_init_all_subpops"
        assert coordinates[f"{prefix}::{init_site}"].coordinates[0] == (
            date(2026, 1, 5),
            date(2026, 1, 6),
            date(2026, 1, 7),
        )
        assert (
            coordinates[f"{prefix}::{init_site}"].dimensions[0] == "initialization_date"
        )
        daily_sites = (
            ("log_rt_single", "rt_single", "rt_single_adjusted")
            if kind == "population"
            else (
                "log_rt_baseline",
                "rt_baseline",
                "rt_subpop",
                "rt_subpop_adjusted",
                "subpop_deviations",
            )
        )
        for site in daily_sites:
            record = coordinates[f"{prefix}::{site}"]
            assert record.coordinates[0] == daily[3:]
            assert record.dimensions[0] == "rt_date"
            if site in (
                "log_rt_single",
                "rt_single",
                "rt_single_adjusted",
                "log_rt_baseline",
                "rt_baseline",
            ):
                assert record.dimensions[1] == "single_process"
                assert record.coordinates[1] == (0,)
            else:
                assert record.dimensions[1] == "subpopulation"
                assert record.coordinates[1] == population_labels
        if kind == "mobility":
            assert coordinates[f"{prefix}::susceptible_fraction"].coordinates == (
                daily,
                population_labels,
            )
        for site, record in coordinates.items():
            assert record.event_shape == values[site].shape
            assert record.event_shape == tuple(map(len, record.coordinates))
            if not record.auxiliary_coordinates:
                continue
            suffix = "_weekly" if site.endswith("_weekly") else "_coarse"
            daily_site = site.removesuffix(suffix)
            expanded = _expand_by_dates(values[site], record, daily[3:])
            if daily_site == "subpop_deviations":
                np.testing.assert_allclose(values[site].sum(axis=-1), 0, atol=1e-12)
                assert "Zero-sum" in dict(record.attributes)["description"]
            np.testing.assert_allclose(expanded, values[f"{prefix}::{daily_site}"])
        assert not any(
            site.endswith("_state") or "decentered" in site for site in coordinates
        )

    for site, fitted in data._site_coordinates.items():
        extended = prediction._prediction_site_coordinates[site]
        assert (
            extended.coordinates[0][: len(fitted.coordinates[0])]
            == fitted.coordinates[0]
        )
        assert extended.dimensions == fitted.dimensions
    if cadence == "weekly":
        site = (
            "log_rt_single_weekly" if kind == "population" else "log_rt_baseline_weekly"
        )
        assert data._site_coordinates[site].coordinates[0] == (
            date(2026, 1, 10),
            date(2026, 1, 17),
        )
        assert prediction._prediction_site_coordinates[site].coordinates[0][-1] == date(
            2026, 1, 31
        )


@pytest.mark.parametrize("parameterization", ["innovation", "state"])
def test_nested_weekly_stepwise_alignment(parameterization: Parameterization) -> None:
    """Nested periods use daily units and preserve the outer week's partial boundaries."""
    model = _model("population", "nested", parameterization)
    model.observations["weekly_counts"] = count_process(
        "weekly_counts", DeterministicVariable("weekly_rate", 0.1), aggregation="weekly"
    )
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-08", "2026-01-16"], [1, 2])},
        population_size=10000,
    )
    request = data.prepare_prediction(end_date="2026-01-25")
    for coordinates, kwargs, daily in (
        (data._site_coordinates, data.model_kwargs, data.daily_dates),
        (
            request._prediction_site_coordinates,
            request.model_kwargs,
            request.daily_dates,
        ),
    ):
        values = _sample(model, kwargs)
        coarse = coordinates["log_rt_single_coarse"]
        weekly = coordinates["log_rt_single_weekly"]
        assert coarse.auxiliary_coordinates[0][2][0] == date(2026, 1, 4)
        assert coarse.coordinates[0][0] == date(2026, 1, 17)
        assert weekly.auxiliary_coordinates[0][2][0] == date(2026, 1, 4)
        assert weekly.coordinates[0][0] == date(2026, 1, 10)
        for site, record in (
            ("log_rt_single_coarse", coarse),
            ("log_rt_single_weekly", weekly),
        ):
            assert values[site].shape == record.event_shape
            np.testing.assert_allclose(
                _expand_by_dates(values[site], record, daily[3:]),
                values[f"{model.latent.name}::log_rt_single"],
            )
        assert values["weekly_counts_predicted"].shape[0] == (len(daily) - 6) // 7
    assert data._site_coordinates["log_rt_single_coarse"].event_shape == (1, 1)
    assert request._prediction_site_coordinates["log_rt_single_coarse"].event_shape == (
        2,
        1,
    )
    assert request._prediction_site_coordinates["log_rt_single_coarse"].coordinates[
        0
    ] == (date(2026, 1, 17), date(2026, 1, 31))


@pytest.mark.parametrize("named", [False, True])
def test_coordinate_retention(
    modeldata_model_factory: Callable[..., MultiSignalModel], named: bool
) -> None:
    """Prediction requests share immutable fitted records and retain prepared settings."""
    model = modeldata_model_factory()
    data = prepare_model_data(
        model,
        {"counts": ObservationData(["2026-01-08"], [1])},
        population_size=10000,
        subpopulations=SubpopulationData([("Only", 1.0)]) if named else None,
    )
    original = dict(data._site_coordinates)
    model.latent.single_rt_process = _process("weekly", "state", "changed")
    first = data.prepare_prediction(end_date="2026-01-09")
    second = data.prepare_prediction(end_date="2026-01-20")
    for site, record in original.items():
        assert first._fitted_site_coordinates[site] is record
        assert second._fitted_site_coordinates[site] is record
    assert first._fitted_site_coordinates is second._fitted_site_coordinates
    assert first._fitted_site_coordinates is data._site_coordinates
    assert first._prediction_site_coordinates is not second._prediction_site_coordinates
    assert data._site_coordinates == original
    assert "log_rt_single_weekly" not in second._prediction_site_coordinates
    assert first._prediction_site_coordinates[
        "latent_infections_by_subpop"
    ].coordinates[1] == (("Only",) if named else (0,))
    record = original["latent_infections"]
    with pytest.raises(FrozenInstanceError):
        setattr(record, "event_shape", (99,))
    with pytest.raises(TypeError):
        first._fitted_site_coordinates["changed"] = record
    with pytest.raises(TypeError):
        first._prediction_site_coordinates["changed"] = record
    assert second._fitted_site_coordinates == original
    assert data._site_coordinates == original
    assert second._prediction_site_coordinates["latent_infections"].coordinates[0][
        -1
    ] == date(2026, 1, 20)


@pytest.mark.parametrize("irregular", [False, True])
def test_weekly_likelihood_masks(
    modeldata_model_factory: Callable[..., MultiSignalModel], irregular: bool
) -> None:
    """Weekly participation marks seven daily cells only for fitted populations."""
    data = prepare_model_data(
        modeldata_model_factory(
            subpop=True, weekly=True, irregular=irregular, reporting=True
        ),
        {
            "counts": ObservationData(
                ["2026-01-10", "2026-01-10", "2026-01-17"],
                [1, None, 2],
                subpopulations=["B", "A", "A"],
                reporting_cutoff_date="2026-01-10",
            )
        },
        population_size=10000,
        subpopulations=SubpopulationData([("B", 0.6), ("A", 0.4)]),
    )
    weekly = data._site_coordinates["counts_predicted"].observation
    daily = data._site_coordinates["counts_predicted_daily"].observation
    assert weekly.used_in_likelihood == (True, False, False, False)
    expected_daily = np.zeros((17, 2), dtype=bool)
    expected_daily[3:10, 0] = True
    np.testing.assert_array_equal(
        np.asarray(daily.used_in_likelihood).reshape(17, 2), expected_daily
    )
    fitted = data._site_coordinates["counts_obs"]
    observed = data._observed_site_coordinates["counts_obs"]
    if irregular:
        assert fitted.event_shape == (1,)
        assert fitted.observation.used_in_likelihood == (True,)
        assert observed.observation.used_in_likelihood == (True, False, False)
        assert dict((name, values) for name, _, values in fitted.auxiliary_coordinates)[
            "counts_row_source_row"
        ] == (0,)
    else:
        assert fitted.observation.used_in_likelihood is weekly.used_in_likelihood


def test_period_output_scope() -> None:
    """Daily processes need no period records and nested weekly anchors remain required."""
    process = _process("daily", "state", "daily")
    assert (
        _period_outputs(
            process,
            name_prefix="custom",
            population_dimension="single_process",
            first_day_dow=3,
        )
        == ()
    )
    nested = StepwiseTemporalProcess(
        WeeklyTemporalProcess(process, start_dow=6), step_size=2
    )
    with pytest.raises(ValueError, match="first_day_dow is required"):
        _period_outputs(
            nested,
            name_prefix="invalid",
            population_dimension="single_process",
            first_day_dow=3,
        )


def test_ascertainment_history_coordinates() -> None:
    """Weekly ascertainment starts at history start, unlike the Rt calendar."""
    from pyrenew.ascertainment import IndependentAscertainment
    from pyrenew.modeldata.coordinates import _latent_coordinates

    ascertainment = IndependentAscertainment(
        "asc",
        {
            "counts": DeterministicVariable("rate", 0.1),
            "fixed": DeterministicVariable("fixed_rate", 0.2),
        },
        temporal_processes={"counts": _process("nested", "innovation", "asc")},
    )
    for end in (16, 25):
        daily = tuple(date(2026, 1, day) for day in range(5, end + 1))
        coordinates = _latent_coordinates(
            ascertainment._time_outputs(first_day_dow=daily[0].weekday()),
            daily_dates=daily,
            n_init=3,
            subpopulation_labels=(0,),
        )
        with numpyro.handlers.seed(rng_seed=7), numpyro.handlers.trace() as trace:
            ascertainment.sample(len(daily), first_day_dow=daily[0].weekday())
        assert coordinates["asc_fixed"].event_shape == ()
        assert coordinates["asc_counts"].coordinates == (daily,)
        for site in ("asc_counts_weekly", "asc_counts_coarse"):
            record = coordinates[site]
            assert record.auxiliary_coordinates[0][2][0] == date(2026, 1, 4)
            assert record.event_shape == trace[site]["value"].shape
            deviations = _expand_by_dates(
                np.asarray(trace[site]["value"]), record, daily
            )[:, 0]
            from scipy.special import expit, logit

            np.testing.assert_allclose(
                expit(logit(0.1) + deviations), trace["asc_counts"]["value"]
            )
