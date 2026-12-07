"""Load the fictional three-signal snapshot used in the modeldata tutorial."""

import json
from importlib.resources import files
from typing import Any

import polars as pl


def load_modeldata_example() -> dict[str, pl.DataFrame]:
    """Load dated hospital counts, ED counts, wastewater samples, and simulated truth.

    Returns
    -------
    dict[str, pl.DataFrame]
        Tables keyed by ``hospital``, ``ed``, ``wastewater``, and ``truth``, with
        dates parsed as Polars dates. The March 31, 2026 snapshot contains weekly
        hospital counts through March 21, daily ED counts through March 30, and
        irregular wastewater samples through March 27. Observation tables retain
        their feed column names and include an ``as_of`` date. Wastewater values
        are concentrations in copies/mL; take their natural log when preparing
        inputs for the tutorial's measurement process. The truth table is for plotting
        and comparison; it is not an observation input. See
        ``load_modeldata_example_metadata()`` for the reporting cutoff and PMFs.
    """
    directory = files("pyrenew.datasets") / "modeldata_example"
    filenames = {
        "hospital": "weekly_hospital_admissions.csv",
        "ed": "daily_ed_visits.csv",
        "wastewater": "wastewater.csv",
        "truth": "daily_truth.csv",
    }
    tables: dict[str, pl.DataFrame] = {}
    for name, filename in filenames.items():
        with (directory / filename).open("rb") as stream:
            tables[name] = pl.read_csv(stream, try_parse_dates=True)
    return tables


def load_modeldata_example_metadata() -> dict[str, Any]:
    """Load the example's snapshot dates, population, and simulation parameters.

    Returns
    -------
    dict[str, Any]
        Metadata with ISO date strings and the parameters used to generate the
        tables. ``ed.reporting_cutoff_date`` is March 30, 2026; the snapshot's
        ``as_of`` date is March 31. Only ED counts have a reporting-delay PMF.
        These are illustrative parameters, not surveillance estimates.
    """
    path = files("pyrenew.datasets") / "modeldata_example" / "metadata.json"
    with path.open("r", encoding="utf-8") as stream:
        metadata: dict[str, Any] = json.load(stream)
    return metadata
