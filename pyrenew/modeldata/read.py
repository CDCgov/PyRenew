"""Read dated observation rows from Polars tables and local files."""

from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import polars as pl

from pyrenew.modeldata.types import NumericValue, ObservationData, _date, _label, _value

_REQUIRED = {"observation", "date", "value"}
_COLUMNS = _REQUIRED | {"subpopulation", "sensor"}


def read_observations_from_frame(frame: pl.DataFrame) -> dict[str, ObservationData]:
    """Read one observation object per process from a Polars table.

    Parameters
    ----------
    frame
        Table with observation, date, and value columns and optional subpopulation
        and sensor columns. Additional columns are rejected. Values must be numeric
        or missing; labels must be strings. Dates follow ObservationData rules.

    Returns
    -------
    dict[str, ObservationData]
        Processes in first-appearance order, retaining input row order within
        each process. Reporting cutoffs are unset and may be assigned afterward.
        Rows with missing values are preserved and contribute to the training
        coverage inferred by prepare_model_data().
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("frame must be a Polars DataFrame")
    if not _REQUIRED <= set(frame.columns) or set(frame.columns) - _COLUMNS:
        raise ValueError(
            f"Required columns: {sorted(_REQUIRED)}; accepted columns: {sorted(_COLUMNS)}"
        )
    groups: dict[str, list[tuple[date, NumericValue, str | None, str | None]]] = {}
    for i, row in enumerate(frame.iter_rows(named=True)):
        try:
            name = _label(row["observation"], optional=False)
        except (TypeError, ValueError) as error:
            raise type(error)(f"frame row {i}, observation: {error}") from error
        assert name is not None
        try:
            entry = (
                _date(row["date"]),
                _value(row["value"]),
                _label(row.get("subpopulation")),
                _label(row.get("sensor")),
            )
        except (TypeError, ValueError) as error:
            raise type(error)(
                f"Observation {name!r}, frame row {i}: {error}"
            ) from error
        if name not in groups:
            groups[name] = []
        groups[name].append(entry)
    return {
        name: ObservationData(
            [row[0] for row in rows],
            [row[1] for row in rows],
            subpopulations=[row[2] for row in rows],
            sensors=[row[3] for row in rows],
        )
        for name, rows in groups.items()
    }


def _csv_value(value: str | None) -> int | float | None:
    """Parse CSV numbers without rounding integer values through a float.

    Returns
    -------
    int | float | None
        Parsed number, or None for a missing value.
    """
    if value is None or value in ("", "NA"):
        return None
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid numeric value {value!r}") from error
    if parsed.is_nan():
        return None
    if not parsed.is_finite():
        raise ValueError("value must be finite or missing")
    return (
        int(parsed) if parsed == parsed.to_integral_value() else _value(float(parsed))
    )


def read_observations_from_file(path: str | Path) -> dict[str, ObservationData]:
    """Read dated observations from a local CSV or Parquet file.

    Parameters
    ----------
    path
        Local path ending in .csv or .parquet (case insensitive). CSV labels retain
        leading zeros and literal NA. Empty optional labels are null. Empty, NA,
        and NaN value fields are missing. Other columns follow the frame reader.

    Returns
    -------
    dict[str, ObservationData]
        Dated observations with reporting cutoffs unset. File-access exceptions
        are preserved; invalid rows identify the process and file row.
        Rows with missing values are preserved for training coverage.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return read_observations_from_frame(pl.read_parquet(path))
    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a .csv or .parquet file")
    frame = pl.read_csv(path, infer_schema=False)
    if not _REQUIRED <= set(frame.columns) or set(frame.columns) - _COLUMNS:
        return read_observations_from_frame(frame)
    values: list[NumericValue] = []
    for i, row in enumerate(frame.iter_rows(named=True)):
        try:
            values.append(_csv_value(row["value"]))
        except (TypeError, ValueError) as error:
            raise type(error)(
                f"Observation {row['observation']!r}, frame row {i}: {error}"
            ) from error
    frame = frame.with_columns(pl.Series("value", values, dtype=pl.Object))
    for column in ("subpopulation", "sensor"):
        if column in frame.columns:
            frame = frame.with_columns(
                pl.when(pl.col(column) == "")
                .then(None)
                .otherwise(pl.col(column))
                .alias(column)
            )
    return read_observations_from_frame(frame)
