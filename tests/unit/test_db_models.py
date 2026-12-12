"""Schema tests: they inspect metadata only, so no database connection is needed."""

from __future__ import annotations

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db.enums import ModelTag
from app.db.models import Base

# Columns promised by blueprint Section 8 (extra additive columns are allowed).
BLUEPRINT_COLUMNS: dict[str, set[str]] = {
    "datasets": {
        "id",
        "name",
        "file_path",
        "sha256",
        "rows",
        "cols",
        "task_type",
        "target",
        "created_at",
    },
    "baselines": {"id", "dataset_id", "stats_json", "created_at"},
    "experiments": {"id", "dataset_id", "status", "started_at", "finished_at"},
    "model_versions": {
        "id",
        "experiment_id",
        "algo",
        "version",
        "mlflow_run_id",
        "cv_mean",
        "test_score",
        "latency_ms",
        "size_kb",
        "params_json",
        "tag",
        "created_at",
    },
    "predictions_log": {
        "id",
        "request_id",
        "model_version",
        "input_json",
        "prediction",
        "probability",
        "ground_truth",
        "created_at",
    },
    "drift_reports": {
        "id",
        "model_version",
        "window_start",
        "window_end",
        "psi_json",
        "ks_json",
        "pred_psi",
        "perf_metric",
        "perf_drop",
        "data_penalty",
        "pred_penalty",
        "perf_penalty",
        "health_score",
        "status",
        "created_at",
    },
    "alerts": {
        "id",
        "model_version",
        "severity",
        "title",
        "detail_json",
        "created_at",
        "resolved_at",
    },
    "retrain_jobs": {
        "id",
        "reason",
        "status",
        "challenger_version",
        "champion_version",
        "decision",
        "created_at",
        "finished_at",
    },
    "config_audit": {"id", "key", "old_value", "new_value", "changed_at"},
}


def test_exactly_nine_blueprint_tables_exist() -> None:
    assert set(Base.metadata.tables) == set(BLUEPRINT_COLUMNS)
    assert len(Base.metadata.tables) == 9


@pytest.mark.parametrize("table_name", sorted(BLUEPRINT_COLUMNS))
def test_table_contains_all_blueprint_columns(table_name: str) -> None:
    actual = {column.name for column in Base.metadata.tables[table_name].columns}
    missing = BLUEPRINT_COLUMNS[table_name] - actual
    assert not missing, f"{table_name} is missing blueprint columns: {missing}"


def test_all_ddl_compiles_for_postgresql() -> None:
    dialect = postgresql.dialect()
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=dialect))
        assert table.name in ddl
        for index in table.indexes:
            assert str(CreateIndex(index).compile(dialect=dialect))


def test_one_champion_per_registered_name_is_enforced_by_partial_unique_index() -> None:
    table = Base.metadata.tables["model_versions"]
    index = next(i for i in table.indexes if i.name == "uq_model_versions_one_champion_per_name")
    assert index.unique
    ddl = str(CreateIndex(index).compile(dialect=postgresql.dialect()))
    assert f"tag = '{ModelTag.CHAMPION.value}'" in ddl


def test_request_id_is_unique() -> None:
    table = Base.metadata.tables["predictions_log"]
    unique_indexes = [i for i in table.indexes if i.unique]
    assert any([c.name for c in i.columns] == ["request_id"] for i in unique_indexes)
