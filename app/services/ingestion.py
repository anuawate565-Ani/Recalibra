"""M1 - Ingestion and validation: read CSV/XLSX, profile columns, enforce rules, store parquet.

Rules (blueprint M1):
* target column must exist and must not contain missing labels      -> reject
* target needs at least 2 distinct values                           -> reject
* a column with more than 60% missing values                        -> warning
* fewer than 100 rows                                               -> warning
* numeric target with more than 15 unique values = regression, else classification
"""

from __future__ import annotations

import csv
import hashlib
import io
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.enums import TaskType
from app.db.models import Dataset
from app.utils.logger import get_logger

logger = get_logger(__name__)

MIN_ROWS = 100
MISSING_WARNING_PCT = 60.0
REGRESSION_MIN_UNIQUE = 16
NUMERIC_PARSE_RATIO = 0.95
DATETIME_PARSE_RATIO = 0.90
TEXT_AVG_LENGTH = 40
MAX_CLASSES_WARNING = 50
MIN_CLASS_SHARE_WARNING = 0.05
_DATE_HINT = r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}:\d{2}"
_CSV_ENCODINGS = ("utf-8-sig", "latin-1")


class IngestionError(ValueError):
    """An uploaded dataset broke a validation rule. The message is safe to show to users."""


@dataclass
class ColumnProfile:
    """Per-column summary shown on the Upload screen."""

    name: str
    kind: str  # numeric | categorical | datetime | text
    missing_pct: float
    n_unique: int
    sample: list[str]


@dataclass
class DatasetProfile:
    """Dataset-level summary, stored as JSON in ``datasets.profile_json``."""

    rows: int
    cols: int
    duplicate_rows: int
    encoding: str
    delimiter: str
    target: str
    task_type: str
    target_summary: dict[str, Any]
    columns: list[ColumnProfile]
    warnings: list[str] = field(default_factory=list)

    @property
    def column_kinds(self) -> dict[str, str]:
        """Map of column name to its inferred kind."""
        return {column.name: column.kind for column in self.columns}

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return asdict(self)


def sha256_bytes(content: bytes) -> str:
    """SHA-256 of the raw uploaded bytes (lineage and duplicate detection)."""
    return hashlib.sha256(content).hexdigest()


def _decode(content: bytes) -> tuple[str, str]:
    """Decode CSV bytes: UTF-8 first, Latin-1 as a fallback (it never fails)."""
    for encoding in _CSV_ENCODINGS:
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise IngestionError(
        "Could not decode the CSV file."
    )  # pragma: no cover - latin-1 always works


def _detect_delimiter(text: str) -> str:
    """Guess the delimiter from the first lines; default to a comma."""
    sample = "\n".join(text.splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_upload(content: bytes, filename: str) -> tuple[pd.DataFrame, str, str]:
    """Read a CSV or XLSX upload.

    Returns:
        ``(frame, encoding, delimiter)``; encoding and delimiter are ``"n/a"`` for Excel.

    Raises:
        IngestionError: for empty, unsupported or unreadable files.
    """
    if not content:
        raise IngestionError("The uploaded file is empty.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        try:
            frame = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        except Exception as exc:  # openpyxl raises many types for corrupt files
            raise IngestionError(f"Could not read the Excel file: {exc}") from exc
        return frame, "n/a", "n/a"
    if suffix == ".csv":
        text, encoding = _decode(content)
        delimiter = _detect_delimiter(text)
        try:
            frame = pd.read_csv(io.StringIO(text), sep=delimiter)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise IngestionError(f"Could not parse the CSV file: {exc}") from exc
        return frame, encoding, delimiter
    raise IngestionError(
        f"Unsupported file type '{suffix or 'none'}'. Upload a .csv or .xlsx file."
    )


def _is_datetime_like(values: pd.Series) -> bool:
    """True when most strings look like dates or timestamps."""
    if values.str.contains(_DATE_HINT, regex=True).mean() < DATETIME_PARSE_RATIO:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= DATETIME_PARSE_RATIO)


def infer_kind(series: pd.Series) -> str:
    """Classify a column as numeric, datetime, text or categorical."""
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna()
    if non_null.empty:
        return "categorical"
    as_text = non_null.astype(str)
    numeric_ratio = pd.to_numeric(as_text, errors="coerce").notna().mean()
    if numeric_ratio >= NUMERIC_PARSE_RATIO:
        return "numeric"
    if _is_datetime_like(as_text):
        return "datetime"
    if as_text.str.len().mean() >= TEXT_AVG_LENGTH:
        return "text"
    return "categorical"


def detect_task_type(target: pd.Series, override: TaskType | None = None) -> TaskType:
    """Numeric target with more than 15 unique values = regression, otherwise classification."""
    is_numeric = False
    if not pd.api.types.is_bool_dtype(target):
        numeric = pd.to_numeric(target, errors="coerce")
        is_numeric = bool(numeric.notna().all())
    if override is TaskType.REGRESSION and not is_numeric:
        raise IngestionError("Regression needs a numeric target, but this target contains text.")
    if override is not None:
        return override
    if is_numeric and target.nunique() >= REGRESSION_MIN_UNIQUE:
        return TaskType.REGRESSION
    return TaskType.CLASSIFICATION


def normalize_frame(df: pd.DataFrame, kinds: dict[str, str]) -> pd.DataFrame:
    """Coerce every column to its inferred type so the parquet file is clean and typed."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        series = df[col]
        kind = kinds[col]
        if kind == "numeric":
            out[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        elif kind == "datetime":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[col] = pd.to_datetime(series, errors="coerce", format="mixed")
        else:
            as_object = series.astype(object).where(series.notna(), None)
            out[col] = as_object.map(lambda v: None if v is None else str(v))
    return out


def _summarize_target(
    target: pd.Series, task: TaskType, warnings_list: list[str]
) -> dict[str, Any]:
    """Class counts for classification, or mean/std/min/max for regression."""
    if task is TaskType.REGRESSION:
        numeric = pd.to_numeric(target).astype(float)
        return {
            "mean": float(numeric.mean()),
            "std": float(numeric.std(ddof=0)),
            "min": float(numeric.min()),
            "max": float(numeric.max()),
        }
    counts = target.astype(str).value_counts()
    shares = counts / counts.sum()
    if len(counts) > MAX_CLASSES_WARNING:
        warnings_list.append(f"Target has {len(counts)} classes; results may be weak.")
    if shares.min() < MIN_CLASS_SHARE_WARNING:
        warnings_list.append(
            f"Target is imbalanced: the rarest class is {shares.min() * 100:.1f}% of rows."
        )
    return {"classes": {str(k): int(v) for k, v in counts.items()}}


def validate_and_profile(
    df_raw: pd.DataFrame,
    target: str,
    *,
    encoding: str,
    delimiter: str,
    task_override: TaskType | None = None,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Apply the M1 rules, profile every column and return the normalized frame.

    Raises:
        IngestionError: if a hard rule is broken (missing target, single class, ...).
    """
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise IngestionError("The file has no data rows.")
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        raise IngestionError(f"Duplicate column names found: {', '.join(dups)}.")
    if target not in df.columns:
        raise IngestionError(
            f"Target column '{target}' was not found. Available columns: {', '.join(df.columns)}."
        )
    if len(df.columns) < 2:
        raise IngestionError("The dataset needs at least one feature column besides the target.")

    target_raw = df[target]
    n_missing_target = int(target_raw.isna().sum())
    if n_missing_target:
        raise IngestionError(
            f"Target '{target}' has {n_missing_target} missing values. "
            "Remove or fill those rows, then upload again."
        )
    if target_raw.nunique(dropna=True) < 2:
        raise IngestionError(f"Target '{target}' has only one distinct value; nothing to learn.")

    task = detect_task_type(target_raw, task_override)
    warnings_list: list[str] = []
    if len(df) < MIN_ROWS:
        warnings_list.append(f"Only {len(df)} rows (under {MIN_ROWS}); results will be unreliable.")
    duplicates = int(df.duplicated().sum())
    if duplicates:
        warnings_list.append(f"{duplicates} duplicate rows found.")
    target_summary = _summarize_target(target_raw, task, warnings_list)

    kinds: dict[str, str] = {}
    for col in df.columns:
        if col == target:
            kinds[col] = "numeric" if task is TaskType.REGRESSION else "categorical"
        else:
            kinds[col] = infer_kind(df[col])

    all_missing = [c for c in df.columns if c != target and df[c].isna().all()]
    if all_missing:
        warnings_list.append(f"Columns with no values are ignored: {', '.join(all_missing)}.")

    columns: list[ColumnProfile] = []
    for col in df.columns:
        series = df[col]
        missing_pct = round(float(series.isna().mean()) * 100, 2)
        if col != target and missing_pct > MISSING_WARNING_PCT:
            warnings_list.append(f"'{col}' is {missing_pct}% missing.")
        if kinds[col] == "text" and col != target:
            warnings_list.append(f"'{col}' looks like free text and will not be used as a feature.")
        if kinds[col] == "datetime" and col != target:
            warnings_list.append(
                f"'{col}' is a date column; extract numeric parts before using it."
            )
        non_null = series.dropna()
        columns.append(
            ColumnProfile(
                name=col,
                kind=kinds[col],
                missing_pct=missing_pct,
                n_unique=int(non_null.nunique()),
                sample=[str(v) for v in non_null.head(5).tolist()],
            )
        )

    normalized = normalize_frame(df, kinds)
    profile = DatasetProfile(
        rows=len(df),
        cols=len(df.columns),
        duplicate_rows=duplicates,
        encoding=encoding,
        delimiter=delimiter,
        target=target,
        task_type=task.value,
        target_summary=target_summary,
        columns=columns,
        warnings=warnings_list,
    )
    return normalized, profile


def ingest_dataset(
    db: Session,
    *,
    name: str,
    filename: str,
    content: bytes,
    target: str,
    task_type: TaskType | None = None,
) -> tuple[Dataset, DatasetProfile]:
    """Validate an upload, store it as parquet and create its ``datasets`` row.

    The caller owns the transaction (commit or rollback).

    Raises:
        IngestionError: when the file is too large or fails validation.
    """
    settings = get_settings()
    if len(content) > settings.max_upload_bytes:
        raise IngestionError(f"File is larger than {settings.max_upload_mb} MB.")
    frame_raw, encoding, delimiter = read_upload(content, filename)
    normalized, profile = validate_and_profile(
        frame_raw, target, encoding=encoding, delimiter=delimiter, task_override=task_type
    )
    dataset = Dataset(
        name=name.strip() or Path(filename).stem,
        file_path="",
        sha256=sha256_bytes(content),
        rows=profile.rows,
        cols=profile.cols,
        task_type=profile.task_type,
        target=target,
        profile_json=profile.to_dict(),
    )
    db.add(dataset)
    db.flush()  # assigns dataset.id, needed for the file name
    settings.ensure_directories()
    path = settings.datasets_dir / f"{dataset.id}.parquet"
    normalized.to_parquet(path, index=False)
    dataset.file_path = str(path)
    db.flush()
    logger.info(
        "Dataset ingested",
        extra={"dataset_id": dataset.id, "rows": profile.rows, "task": profile.task_type},
    )
    return dataset, profile


def load_dataset_frame(dataset: Dataset) -> pd.DataFrame:
    """Load the normalized parquet copy of a dataset."""
    path = Path(dataset.file_path)
    if not path.is_file():
        raise IngestionError(f"Stored dataset file is missing: {path}")
    return pd.read_parquet(path)


def load_column_kinds(dataset: Dataset) -> dict[str, str]:
    """Column kinds recorded at upload time (``profile_json["columns"]``)."""
    return {column["name"]: column["kind"] for column in dataset.profile_json["columns"]}
