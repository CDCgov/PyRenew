"""Generate the fictional January–March 2026 modeldata tutorial snapshot.

Run ``python -m pyrenew.datasets.datagen_modeldata`` from the repository root.
Add ``--plot`` to also write the README wave figure (requires Matplotlib).
The three signals share a prescribed infection curve; no model fitting is used.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

OUTPUT_DIR = Path(__file__).parent / "modeldata_example"
START = date(2026, 1, 1)
AS_OF = date(2026, 3, 31)
ED_CUTOFF = date(2026, 3, 30)
HOSPITAL_END = date(2026, 3, 28)
FIRST_WEEK_START = date(2025, 12, 28)
POPULATION = 1_000_000
JURISDICTION = "XX"
DISEASE = "covid"
ED_RATE = 0.05
HOSPITAL_RATE = 0.015
ED_CONCENTRATION = 60.0
HOSPITAL_CONCENTRATION = 20.0
GENOME_COPIES_PER_INFECTION = 1e9
ML_PER_PERSON_PER_DAY = 150_000.0
WASTEWATER_LOG_SD = 0.25
INFECTION_BASELINE = 700.0
WAVES = [(2200.0, 37.0, 17.0), (1500.0, 105.0, 18.0)]
ED_DELAY = np.array([0.0, 0.1, 0.3, 0.35, 0.2, 0.05])
HOSPITAL_DELAY = np.array(
    [0.0, 0.02, 0.04, 0.08, 0.12, 0.16, 0.18, 0.16, 0.12, 0.08, 0.04]
)
SHEDDING_PMF = np.array([0.0, 0.1, 0.2, 0.25, 0.2, 0.15, 0.1])
REPORTING_PMF = np.array([0.4, 0.3, 0.2, 0.1])
ED_DOW = np.array([1.2, 1.05, 0.98, 0.94, 0.88, 0.8, 1.15])
SAMPLE_DATES = [
    date.fromisoformat(f"2026-{month_day}")
    for month_day in (
        "01-05",
        "01-08",
        "01-12",
        "01-16",
        "01-19",
        "01-23",
        "01-29",
        "02-02",
        "02-05",
        "02-09",
        "02-13",
        "02-18",
        "02-23",
        "02-26",
        "03-02",
        "03-05",
        "03-09",
        "03-13",
        "03-18",
        "03-23",
        "03-27",
    )
]


def _infection_waves(
    days: NDArray[np.float64], parameters: Sequence[tuple[float, float, float]]
) -> list[NDArray[np.float64]]:
    """Compute each Gaussian wave from its amplitude, center, and width.

    Returns
    -------
    list[NDArray[np.float64]]
        One array of infection counts evaluated at ``days`` per wave, in the
        same order as ``parameters``.
    """
    return [
        amplitude * np.exp(-0.5 * ((days - center) / width) ** 2)
        for amplitude, center, width in parameters
    ]


def _sample_counts(
    mean: NDArray[np.float64], concentration: float, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Draw negative-binomial counts with the supplied means and concentration.

    Returns
    -------
    NDArray[np.int64]
        Counts with variance ``mean + mean**2 / concentration``.
    """
    return rng.negative_binomial(concentration, concentration / (concentration + mean))


def generate_modeldata_example(
    output_dir: Path = OUTPUT_DIR, *, seed: int = 20260331
) -> None:
    """Write the tutorial's three observation tables, daily truth, and metadata.

    Parameters
    ----------
    output_dir
        Destination directory. Existing example CSV and metadata files there
        are replaced. Other files are preserved.
    seed
        Random seed for complete counts, ED reporting, and wastewater noise.
    """
    rng = np.random.default_rng(seed)
    history_days = max(len(ED_DELAY), len(HOSPITAL_DELAY), len(SHEDDING_PMF)) - 1
    simulation_start = FIRST_WEEK_START - timedelta(days=history_days)
    dates = [
        simulation_start + timedelta(days=i)
        for i in range((AS_OF - simulation_start).days + 1)
    ]
    time = np.array([(day - START).days for day in dates], dtype=float)
    infections = np.full(len(dates), INFECTION_BASELINE)
    for wave in _infection_waves(time, WAVES):
        infections += wave

    delayed = {
        name: np.convolve(infections, pmf)[: len(dates)][history_days:]
        for name, pmf in {
            "ed": ED_DELAY,
            "hospital": HOSPITAL_DELAY,
            "wastewater": SHEDDING_PMF,
        }.items()
    }
    dates = dates[history_days:]
    infections = infections[history_days:]
    ed_mean = ED_RATE * delayed["ed"] * ED_DOW[[day.weekday() for day in dates]]
    hospital_mean = HOSPITAL_RATE * delayed["hospital"]
    concentration = (
        delayed["wastewater"]
        / POPULATION
        * GENOME_COPIES_PER_INFECTION
        / ML_PER_PERSON_PER_DAY
    )
    complete_ed = _sample_counts(ed_mean, ED_CONCENTRATION, rng)
    daily_hospital = _sample_counts(hospital_mean, HOSPITAL_CONCENTRATION, rng)
    reporting_age = np.array([(ED_CUTOFF - day).days for day in dates])
    reporting_cdf: NDArray[np.float64] = np.cumsum(REPORTING_PMF)
    reporting_cdf[-1] = 1.0
    reporting_proportion = np.where(
        reporting_age < 0,
        0.0,
        reporting_cdf[np.clip(reporting_age, 0, len(REPORTING_PMF) - 1)],
    )
    reported_ed = rng.binomial(complete_ed, reporting_proportion)
    truth = pl.DataFrame(
        {
            "date": dates,
            "infections": infections,
            "expected_ed_complete": ed_mean,
            "ed_complete": complete_ed,
            "ed_reporting_proportion": reporting_proportion,
            "expected_ed_reported": ed_mean * reporting_proportion,
            "ed_reported": reported_ed,
            "expected_hospital_daily": hospital_mean,
            "hospital_daily": daily_hospital,
            "expected_wastewater_log_concentration": np.log(concentration),
        }
    )
    ed = truth.filter(pl.col("date").is_between(START, ED_CUTOFF)).select(
        "date",
        pl.lit(JURISDICTION).alias("state_abb"),
        pl.lit(DISEASE).alias("disease"),
        pl.col("ed_reported").alias("value"),
        pl.lit(AS_OF).alias("as_of"),
    )
    n_weeks = ((HOSPITAL_END - FIRST_WEEK_START).days + 1) // 7
    hospital = pl.DataFrame(
        {
            "weekendingdate": [
                FIRST_WEEK_START + timedelta(days=6 + 7 * i) for i in range(n_weeks)
            ],
            "jurisdiction": [JURISDICTION] * n_weeks,
            "hospital_admissions": daily_hospital[: n_weeks * 7]
            .reshape(n_weeks, 7)
            .sum(axis=1),
            "as_of": [AS_OF] * n_weeks,
        }
    )
    sample_indices = [(day - FIRST_WEEK_START).days for day in SAMPLE_DATES]
    wastewater = pl.DataFrame(
        {
            "sample_collect_date": SAMPLE_DATES,
            "wwtp_name": ["example_catchment"] * len(SAMPLE_DATES),
            "lab_id": ["example_lab"] * len(SAMPLE_DATES),
            "pcr_target_avg_conc": np.exp(
                np.log(concentration[sample_indices])
                + rng.normal(0.0, WASTEWATER_LOG_SD, len(SAMPLE_DATES))
            ),
            "pcr_target_units": ["copies/mL"] * len(SAMPLE_DATES),
            "as_of": [AS_OF] * len(SAMPLE_DATES),
        }
    )
    metadata = {
        "description": "Fictional data for the observation dates tutorial; not surveillance estimates.",
        "seed": seed,
        "as_of": AS_OF.isoformat(),
        "display_start": START.isoformat(),
        "display_end": AS_OF.isoformat(),
        "truth_start": FIRST_WEEK_START.isoformat(),
        "population": POPULATION,
        "jurisdiction": JURISDICTION,
        "disease": DISEASE,
        "subpopulations": [["example_catchment", 1.0]],
        "infections": {
            "baseline": INFECTION_BASELINE,
            "waves": [
                {"amplitude": a, "center_days_after_jan_1": c, "width_days": w}
                for a, c, w in WAVES
            ],
            "formula": "baseline + sum(amplitude * exp(-0.5 * ((day - center) / width)**2))",
            "history_days_before_truth_start": history_days,
        },
        "ed": {
            "reporting_cutoff_date": ED_CUTOFF.isoformat(),
            "reporting_delay_pmf": REPORTING_PMF.tolist(),
            "infection_to_event_pmf": ED_DELAY.tolist(),
            "ascertainment_rate": ED_RATE,
            "day_of_week_effects_monday_first": ED_DOW.tolist(),
            "negative_binomial_concentration": ED_CONCENTRATION,
        },
        "hospital": {
            "last_week_end": HOSPITAL_END.isoformat(),
            "week_start": "Sunday",
            "week_end": "Saturday",
            "infection_to_event_pmf": HOSPITAL_DELAY.tolist(),
            "ascertainment_rate": HOSPITAL_RATE,
            "daily_negative_binomial_concentration": HOSPITAL_CONCENTRATION,
            "reporting_adjustment": False,
        },
        "wastewater": {
            "sample_dates": [day.isoformat() for day in SAMPLE_DATES],
            "shedding_pmf": SHEDDING_PMF.tolist(),
            "genome_copies_per_infection": GENOME_COPIES_PER_INFECTION,
            "ml_per_person_per_day": ML_PER_PERSON_PER_DAY,
            "log_scale_noise_sd": WASTEWATER_LOG_SD,
            "value_scale": "concentration in copies/mL",
            "model_value_scale": "natural log of concentration in copies/mL",
            "reporting_adjustment": False,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in {
        "daily_ed_visits.csv": ed,
        "weekly_hospital_admissions.csv": hospital,
        "wastewater.csv": wastewater,
        "daily_truth.csv": truth,
    }.items():
        frame.write_csv(output_dir / filename)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def plot_infection_waves(
    output_path: Path = OUTPUT_DIR / "infection_waves.svg",
) -> None:
    """Plot this example's baseline, two infection waves, and their total.

    Parameters
    ----------
    output_path
        Destination for the figure. Its parent directory must exist.

    Notes
    -----
    Uses the generator's constants and requires Matplotlib. The plot extends
    30 days beyond the snapshot to show the second wave's peak.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    end = AS_OF + timedelta(days=30)
    dates = [
        FIRST_WEEK_START + timedelta(days=i)
        for i in range((end - FIRST_WEEK_START).days + 1)
    ]
    days = np.array([(day - START).days for day in dates], dtype=float)
    waves = _infection_waves(days, WAVES)
    total = INFECTION_BASELINE + np.sum(waves, axis=0)

    fig, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    axis.axvspan(AS_OF, end, color="#f0f1f3")
    axis.axhline(INFECTION_BASELINE, color="gray", linestyle="--", label="Baseline")
    for i, wave in enumerate(waves, start=1):
        axis.plot(dates, wave, linewidth=2, label=f"Wave {i}")
    axis.plot(
        dates, total, color="#263746", linewidth=2.5, label="Baseline + both waves"
    )
    axis.axvline(AS_OF, color="gray", linestyle=":", label=f"{AS_OF:%b %d} snapshot")
    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=(1, 15)))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axis.set(
        xlim=(FIRST_WEEK_START, end),
        ylim=(0, max(total) * 1.1),
        xlabel=f"Date · {START.year}",
        ylabel="Prescribed infections per day",
        title="Prescribed infection trajectory used to generate the observations",
    )
    axis.legend(loc="upper right", frameon=False)
    with plt.rc_context({"svg.hashsalt": "modeldata_example"}):
        fig.savefig(output_path, dpi=180, facecolor="white", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    """Generate the example data and optionally its infection-wave figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for the generated data and optional figure.",
    )
    parser.add_argument("--seed", type=int, default=20260331, help="Simulation seed.")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also save infection_waves.svg; requires Matplotlib.",
    )
    args = parser.parse_args()
    generate_modeldata_example(output_dir=args.output_dir, seed=args.seed)
    if args.plot:
        plot_infection_waves(output_path=args.output_dir / "infection_waves.svg")


if __name__ == "__main__":
    main()
