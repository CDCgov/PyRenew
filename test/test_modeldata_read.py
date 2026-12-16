"""Equivalent inputs from files, tables, and direct construction."""

from pathlib import Path

import polars as pl
import pytest

from pyrenew.modeldata import (
    ObservationData,
    read_observations_from_file,
    read_observations_from_frame,
)


def test_four_routes(tmp_path: Path) -> None:
    """Preserve process order, row order, labels, missing values, and large integers."""
    frame = pl.DataFrame(
        {
            "observation": ["001", "NA", "001"],
            "date": ["2026-01-02", "2026-01-01", "2026-01-01"],
            "value": [2**53 + 1, None, 0],
            "sensor": ["NA", "001", None],
        }
    )
    expected = {
        "001": ObservationData(
            ["2026-01-02", "2026-01-01"], [2**53 + 1, 0], sensors=["NA", None]
        ),
        "NA": ObservationData(["2026-01-01"], [None], sensors=["001"]),
    }
    assert read_observations_from_frame(frame) == expected
    for suffix in ["CSV", "parquet"]:
        path = tmp_path / f"input.{suffix}"
        if suffix == "CSV":
            frame.write_csv(path)
        else:
            frame.write_parquet(path)
        result = read_observations_from_file(path)
        assert list(result) == ["001", "NA"]
        assert result == expected


def test_csv_missing_precision_and_labels(tmp_path: Path) -> None:
    """CSV missing-value rules apply to values without changing label strings."""
    path = tmp_path / "input.csv"
    path.write_text(
        "observation,date,value,subpopulation\n001,2026-01-01,9007199254740993.0,NA\n001,2026-01-02,NA,001\n001,2026-01-03,NaN,\n001,2026-01-04,,\n"
    )
    data = read_observations_from_file(path)["001"]
    assert data.values == (2**53 + 1, None, None, None)
    assert data.subpopulations == ("NA", "001", None, None)
    assert data.reporting_cutoff_date is None


def test_frame_errors_and_empty(tmp_path: Path) -> None:
    """Readers reject schema errors and preserve empty schemas and file errors."""
    frame = pl.DataFrame(
        schema={"observation": pl.String, "date": pl.Date, "value": pl.Float64}
    )
    assert read_observations_from_frame(frame) == {}
    with pytest.raises(ValueError, match="accepted columns"):
        read_observations_from_frame(frame.with_columns(pl.lit(1).alias("extra")))
    with pytest.raises(ValueError):
        read_observations_from_frame(frame.drop("value"))
    with pytest.raises(FileNotFoundError):
        read_observations_from_file(tmp_path / "absent.csv")
    with pytest.raises(ValueError, match="csv or .parquet"):
        read_observations_from_file(tmp_path / "input.txt")
    with pytest.raises(ValueError, match="hospital.*frame row 1"):
        read_observations_from_frame(
            pl.DataFrame(
                {
                    "observation": ["ed", "hospital"],
                    "date": ["2026-01-01", "invalid"],
                    "value": [0, 1],
                }
            )
        )


def test_empty_files_and_invalid_csv_values(tmp_path: Path) -> None:
    """Typed empty files are valid and invalid numeric text has process context."""
    frame = pl.DataFrame(
        schema={"observation": pl.String, "date": pl.Date, "value": pl.Float64}
    )
    for suffix in ["csv", "parquet"]:
        path = tmp_path / f"empty.{suffix}"
        if suffix == "csv":
            frame.write_csv(path)
        else:
            frame.write_parquet(path)
        assert read_observations_from_file(path) == {}
    path = tmp_path / "bad.csv"
    path.write_text("observation,date,value\ncounts,2026-01-04,nope\n")
    with pytest.raises(ValueError, match="counts.*frame row 0"):
        read_observations_from_file(path)


def test_invalid_reader_input_types() -> None:
    """Reject unsupported table and path objects before attempting to read them."""
    with pytest.raises(TypeError, match="frame must be a Polars DataFrame"):
        read_observations_from_frame([])
    with pytest.raises(TypeError, match="path must be a string or pathlib.Path"):
        read_observations_from_file(123)


@pytest.mark.parametrize(
    "label,error,message",
    [(None, TypeError, "string label"), (" ", ValueError, "must not be empty")],
)
def test_invalid_observation_labels(
    label: str | None, error: type[Exception], message: str
) -> None:
    """Invalid process labels identify the offending row and retain the error type."""
    frame = pl.DataFrame(
        {
            "observation": ["counts", label],
            "date": ["2026-01-01", "2026-01-02"],
            "value": [1, 2],
        }
    )
    with pytest.raises(error, match=f"frame row 1, observation: .*{message}"):
        read_observations_from_frame(frame)


@pytest.mark.parametrize("value", ["Infinity", "-Infinity"])
def test_csv_infinite_values(tmp_path: Path, value: str) -> None:
    """Reject infinite CSV values with the process name and row number."""
    path = tmp_path / "input.csv"
    path.write_text(f"observation,date,value\ncounts,2026-01-04,{value}\n")
    with pytest.raises(ValueError, match="counts.*frame row 0: .*finite or missing"):
        read_observations_from_file(path)


@pytest.mark.parametrize(
    "contents",
    [
        "observation,date\ncounts,2026-01-04\n",
        "observation,date,value,extra\ncounts,2026-01-04,1,unexpected\n",
    ],
    ids=["missing-column", "unexpected-column"],
)
def test_csv_schema_errors(tmp_path: Path, contents: str) -> None:
    """CSV schema errors use the same validation message as table inputs."""
    path = tmp_path / "input.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match="Required columns: .*accepted columns:"):
        read_observations_from_file(path)


@pytest.mark.parametrize(
    "column,invalid,error",
    [
        ("date", "invalid", ValueError),
        ("value", float("inf"), ValueError),
        ("sensor", " ", ValueError),
        ("subpopulation", 123, TypeError),
    ],
)
def test_interleaved_process_error_rows(
    column: str, invalid: object, error: type[Exception]
) -> None:
    """Grouping processes retains original frame positions in conversion errors."""
    columns = {
        "observation": ["counts", "measure", "counts"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "value": [1, 2, 3],
        "sensor": [None, "S", None],
        "subpopulation": [None, None, None],
    }
    columns[column][2] = invalid
    frame = pl.DataFrame(
        {
            key: pl.Series(key, values, dtype=pl.Object)
            for key, values in columns.items()
        }
    )
    with pytest.raises(error, match="Observation 'counts', frame row 2"):
        read_observations_from_frame(frame)
