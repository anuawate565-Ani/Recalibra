"""Unit tests for M1 ingestion rules (no database needed)."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from app.db.enums import TaskType
from app.services.ingestion import (
    IngestionError,
    detect_task_type,
    infer_kind,
    read_upload,
    validate_and_profile,
)


def _rows(n: int = 150) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [float(i) for i in range(n)],
            "label": ["yes", "no"] * (n // 2),
        }
    )


def test_semicolon_csv_delimiter_is_detected() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "target": [0, 1, 0]})
    frame, encoding, delimiter = read_upload(df.to_csv(index=False, sep=";").encode(), "d.csv")
    assert delimiter == ";"
    assert list(frame.columns) == ["a", "b", "target"]
    assert encoding == "utf-8-sig"


def test_latin1_file_falls_back_to_latin1() -> None:
    content = "name,city\nJosé,Pune\n".encode("latin-1")
    frame, encoding, _ = read_upload(content, "names.csv")
    assert encoding == "latin-1"
    assert frame.iloc[0]["name"] == "José"


def test_xlsx_is_read() -> None:
    buffer = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "target": [0, 1]}).to_excel(buffer, index=False)
    frame, encoding, delimiter = read_upload(buffer.getvalue(), "data.xlsx")
    assert len(frame) == 2
    assert (encoding, delimiter) == ("n/a", "n/a")


def test_empty_and_unsupported_files_are_rejected() -> None:
    with pytest.raises(IngestionError, match="empty"):
        read_upload(b"", "a.csv")
    with pytest.raises(IngestionError, match="Unsupported"):
        read_upload(b"x", "a.json")


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pd.Series(["1.5", "2", "3.25"] * 10), "numeric"),
        (pd.Series(["2024-01-05", "2024-02-11", "2024-03-20"] * 10), "datetime"),
        (pd.Series(["a", "b", "c"] * 10), "categorical"),
        (pd.Series(["this is a long free text description of the thing"] * 30), "text"),
    ],
)
def test_infer_kind(series: pd.Series, expected: str) -> None:
    assert infer_kind(series) == expected


def test_missing_target_column_is_rejected() -> None:
    with pytest.raises(IngestionError, match="not found"):
        validate_and_profile(_rows(), "nope", encoding="utf-8", delimiter=",")


def test_missing_label_values_are_rejected() -> None:
    df = _rows()
    df.loc[3, "label"] = None
    with pytest.raises(IngestionError, match="missing values"):
        validate_and_profile(df, "label", encoding="utf-8", delimiter=",")


def test_single_class_target_is_rejected() -> None:
    df = _rows()
    df["label"] = "yes"
    with pytest.raises(IngestionError, match="only one distinct value"):
        validate_and_profile(df, "label", encoding="utf-8", delimiter=",")


def test_numeric_target_with_many_values_is_regression() -> None:
    df = pd.DataFrame({"x": range(100), "price": [float(i) * 1.7 for i in range(100)]})
    assert detect_task_type(df["price"]) is TaskType.REGRESSION
    _, profile = validate_and_profile(df, "price", encoding="utf-8", delimiter=",")
    assert profile.task_type == "regression"
    assert "mean" in profile.target_summary


def test_regression_override_on_text_target_is_rejected() -> None:
    with pytest.raises(IngestionError, match="numeric"):
        detect_task_type(pd.Series(["a", "b"]), TaskType.REGRESSION)


def test_small_dataset_and_duplicates_produce_warnings() -> None:
    df = pd.concat([_rows(40), _rows(40).iloc[:5]], ignore_index=True)
    _, profile = validate_and_profile(df, "label", encoding="utf-8", delimiter=",")
    joined = " ".join(profile.warnings)
    assert "unreliable" in joined
    assert "duplicate" in joined
    assert profile.duplicate_rows == 5


def test_profile_is_json_friendly() -> None:
    import json

    _, profile = validate_and_profile(_rows(), "label", encoding="utf-8", delimiter=",")
    json.dumps(profile.to_dict(), allow_nan=False)
